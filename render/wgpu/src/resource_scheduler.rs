//! Shared category admission and weak reclamation hooks. GPU ownership stays in
//! caches; the device governor retains only weak callbacks and byte counters.
use std::sync::{
    Arc, Mutex, Weak,
    atomic::{AtomicU64, Ordering},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReclaimClass {
    Idle = 0,
    Cache = 1,
}
/// Recently reused reconstructible pixels may survive ordinary cache churn.
/// Both kinds stay reclaimable under pressure and use the same byte tickets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum EvictionOrder {
    Normal(u64),
    RecentlyReused(u64),
}

pub trait Reclaim: Send + Sync {
    fn oldest(&self) -> Option<u64>;
    fn eviction_order(&self) -> Option<EvictionOrder> {
        self.oldest().map(EvictionOrder::Normal)
    }
    fn evict_oldest(&self) -> bool;
    // Manual release is opt-in. Owners must check both recency and eligibility
    // under a non-blocking lock, then drop the retired resource outside it.
    fn try_trim(&self, _before: u64) -> u64 {
        0
    }
}
struct State {
    hooks: Vec<(ReclaimClass, Weak<dyn Reclaim>)>,
}
struct Inner {
    limits: [u64; 2],
    clock: AtomicU64,
    bytes: [AtomicU64; 2],
    state: Mutex<State>,
}
#[derive(Clone)]
pub struct ResourceScheduler(Arc<Inner>);
impl std::fmt::Debug for ResourceScheduler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ResourceScheduler").finish_non_exhaustive()
    }
}
#[derive(Debug)]
pub struct CacheTicket {
    scheduler: ResourceScheduler,
    class: ReclaimClass,
    bytes: u64,
}
impl CacheTicket {
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }
}
impl Drop for CacheTicket {
    fn drop(&mut self) {
        self.scheduler.0.bytes[self.class as usize].fetch_sub(self.bytes, Ordering::Relaxed);
    }
}
impl ResourceScheduler {
    pub fn new(idle: u64, cache: u64) -> Self {
        Self(Arc::new(Inner {
            limits: [idle, cache],
            clock: AtomicU64::new(0),
            bytes: Default::default(),
            state: Mutex::new(State { hooks: vec![] }),
        }))
    }
    pub fn tick(&self) -> u64 {
        self.0.clock.fetch_add(1, Ordering::Relaxed)
    }
    pub(crate) fn limit(&self, class: ReclaimClass) -> u64 {
        self.0.limits[class as usize]
    }
    pub fn bytes(&self, class: ReclaimClass) -> u64 {
        self.0.bytes[class as usize].load(Ordering::Relaxed)
    }
    #[cfg(test)]
    pub(crate) fn live_reclaimers(&self, class: ReclaimClass) -> usize {
        self.0
            .state
            .lock()
            .unwrap()
            .hooks
            .iter()
            .filter(|(c, hook)| *c == class && hook.strong_count() != 0)
            .count()
    }
    pub fn register(&self, class: ReclaimClass, hook: Arc<dyn Reclaim>) {
        let mut state = self
            .0
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.hooks.retain(|(_, h)| h.strong_count() > 0);
        state.hooks.push((class, Arc::downgrade(&hook)));
    }
    /// A speculative allocation must yield to the foreground without evicting other owners.
    pub fn admit_optional(&self, class: ReclaimClass, bytes: u64) -> Option<CacheTicket> {
        let index = class as usize;
        // The counter is the entire admission invariant. The registry mutex
        // belongs to weak hooks only and is never required to retire a ticket.
        let limit = self.0.limits[index];
        self.0.bytes[index]
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
                used.checked_add(bytes).filter(|&next| next <= limit)
            })
            .ok()?;
        Some(CacheTicket {
            scheduler: self.clone(),
            class,
            bytes,
        })
    }
    pub fn admit(&self, class: ReclaimClass, bytes: u64) -> Option<CacheTicket> {
        let index = class as usize;
        let limit = self.0.limits[index];
        if bytes > limit {
            return None;
        }
        let mut exhausted = false;
        loop {
            if let Some(ticket) = self.admit_optional(class, bytes) {
                return Some(ticket);
            }
            if exhausted {
                return None;
            }
            // Even an unsuccessful scan may race a ticket being released.
            exhausted = !self.evict_one(class);
        }
    }
    pub fn evict_one(&self, class: ReclaimClass) -> bool {
        let state = self
            .0
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let initial_bytes = self.bytes(class);
        let mut hooks: Vec<_> = state
            .hooks
            .iter()
            .filter(|(c, _)| *c == class)
            .filter_map(|(_, hook)| hook.upgrade())
            .collect();
        drop(state);

        while let Some((index, _)) = hooks
            .iter()
            .enumerate()
            .filter_map(|(index, hook)| hook.eviction_order().map(|order| (index, order)))
            .min_by_key(|&(_, age)| age)
        {
            // A checkout can win between oldest() and evict_oldest(). Let
            // the caller recheck its budget if space was freed, otherwise
            // try the remaining owners.
            if hooks.swap_remove(index).evict_oldest() || self.bytes(class) < initial_bytes {
                return true;
            }
        }
        false
    }
    pub fn trim_one(&self, before: u64) -> u64 {
        let Ok(state) = self.0.state.try_lock() else {
            return 0;
        };
        let hooks: Vec<_> = state
            .hooks
            .iter()
            .filter_map(|(_, h)| h.upgrade())
            .collect();
        drop(state);
        hooks
            .iter()
            .map(|owner| owner.try_trim(before))
            .find(|&n| n != 0)
            .unwrap_or(0)
    }
    pub fn reclaim(&self) {
        while self.evict_one(ReclaimClass::Idle) {}
        while self.evict_one(ReclaimClass::Cache) {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    #[test]
    fn queue_progress_is_independent_of_cache_admission() {
        use crate::gpu_runtime::{GpuBudgetConfig, GpuRuntime};
        use std::sync::mpsc;
        use std::time::Duration;

        let runtime = GpuRuntime::new(GpuBudgetConfig::for_adapter(
            wgpu::DeviceType::IntegratedGpu,
            false,
        ))
        .unwrap();
        let first = runtime.register_submission([]).unwrap();
        let lock = runtime.scheduler().0.state.lock().unwrap();
        std::thread::scope(|scope| {
            let (started, start) = mpsc::channel();
            let (answer, result) = mpsc::channel();
            let worker = &runtime;
            scope.spawn(move || {
                started.send(()).unwrap();
                answer.send(worker.submission_progress()).unwrap();
            });
            start.recv().unwrap();
            let progress = result.recv_timeout(Duration::from_secs(1));
            drop(lock);
            assert_eq!(
                progress.expect("queue waited for the cache admission lock"),
                (first.sequence(), 0)
            );
        });
        assert!(runtime.complete_submission(first));
        assert_eq!(
            runtime.submission_progress(),
            (first.sequence(), first.sequence())
        );
    }

    struct Cache(Mutex<Vec<(u64, CacheTicket)>>);
    impl Reclaim for Cache {
        fn oldest(&self) -> Option<u64> {
            self.0.lock().unwrap().first().map(|e| e.0)
        }
        fn evict_oldest(&self) -> bool {
            let item = {
                let mut v = self.0.lock().unwrap();
                if v.is_empty() {
                    None
                } else {
                    Some(v.remove(0))
                }
            };
            item.is_some()
        }
    }
    #[test]
    fn cache_admission_is_shared_and_evicts_the_oldest_owner() {
        let scheduler = ResourceScheduler::new(8, 8);
        let a = Arc::new(Cache(Mutex::new(vec![])));
        let b = Arc::new(Cache(Mutex::new(vec![])));
        scheduler.register(ReclaimClass::Cache, a.clone());
        scheduler.register(ReclaimClass::Cache, b.clone());
        let first = scheduler.admit(ReclaimClass::Cache, 6).unwrap();
        a.0.lock().unwrap().push((scheduler.tick(), first));
        let second = scheduler.admit(ReclaimClass::Cache, 4).unwrap();
        b.0.lock().unwrap().push((scheduler.tick(), second));
        assert!(a.0.lock().unwrap().is_empty());
        assert_eq!(scheduler.bytes(ReclaimClass::Cache), 4);
        assert!(scheduler.admit(ReclaimClass::Cache, 9).is_none());
        assert_eq!(
            scheduler.bytes(ReclaimClass::Cache),
            4,
            "oversize entry preserves useful cache"
        );
        drop(b);
        assert_eq!(scheduler.bytes(ReclaimClass::Cache), 0);
    }
    #[test]
    fn admission_rechecks_the_budget_and_remaining_owners_after_a_missed_eviction() {
        // Another user checks the entry out after the scheduler observes its age.
        struct CheckedOut(Mutex<Option<CacheTicket>>);
        impl Reclaim for CheckedOut {
            fn oldest(&self) -> Option<u64> {
                self.0.lock().unwrap().take().map(|_| 0)
            }
            fn evict_oldest(&self) -> bool {
                false
            }
        }

        for requested in [4, 8] {
            let scheduler = ResourceScheduler::new(0, 8);
            let first = Arc::new(CheckedOut(Mutex::new(
                scheduler.admit(ReclaimClass::Cache, 4),
            )));
            let cached = scheduler.admit(ReclaimClass::Cache, 4).unwrap();
            let second = Arc::new(Cache(Mutex::new(vec![(1, cached)])));
            scheduler.register(ReclaimClass::Cache, first.clone());
            scheduler.register(ReclaimClass::Cache, second.clone());
            let ticket = scheduler.admit(ReclaimClass::Cache, requested).unwrap();
            assert_eq!(ticket.bytes, requested);
            assert_eq!(second.0.lock().unwrap().len(), usize::from(requested == 4));
            assert_eq!(scheduler.bytes(ReclaimClass::Cache), 8);
        }
    }

    #[test]
    fn reclaim_tries_the_next_owner_when_the_oldest_entry_is_unavailable() {
        struct Unavailable;
        impl Reclaim for Unavailable {
            fn oldest(&self) -> Option<u64> {
                Some(0)
            }
            fn evict_oldest(&self) -> bool {
                false
            }
        }

        let scheduler = ResourceScheduler::new(0, 4);
        let first = Arc::new(Unavailable);
        let cached = scheduler.admit(ReclaimClass::Cache, 4).unwrap();
        let second = Arc::new(Cache(Mutex::new(vec![(1, cached)])));
        scheduler.register(ReclaimClass::Cache, first.clone());
        scheduler.register(ReclaimClass::Cache, second.clone());
        scheduler.reclaim();
        assert_eq!(scheduler.bytes(ReclaimClass::Cache), 0);
    }

    #[test]
    fn reclaim_calls_run_outside_the_governor_lock() {
        let scheduler = ResourceScheduler::new(8, 8);
        struct Reentrant(ResourceScheduler);
        impl Reclaim for Reentrant {
            fn oldest(&self) -> Option<u64> {
                Some(self.0.tick())
            }
            fn evict_oldest(&self) -> bool {
                assert_eq!(self.0.bytes(ReclaimClass::Idle), 0);
                false
            }
        }
        let cache = Arc::new(Reentrant(scheduler.clone()));
        scheduler.register(ReclaimClass::Idle, cache.clone());
        assert!(!scheduler.evict_one(ReclaimClass::Idle));
    }
    #[test]
    fn ticket_release_does_not_wait_for_registration() {
        let scheduler = ResourceScheduler::new(4, 0);
        let ticket = scheduler.admit(ReclaimClass::Idle, 4).unwrap();
        let guard = scheduler.0.state.lock().unwrap();
        let (done, receiver) = std::sync::mpsc::channel();
        let task = std::thread::spawn(move || {
            drop(ticket);
            let _ = done.send(());
        });
        let released = receiver.recv_timeout(std::time::Duration::from_secs(1));
        drop(guard);
        task.join().unwrap();
        assert!(released.is_ok());
        assert_eq!(scheduler.bytes(ReclaimClass::Idle), 0);
    }
}

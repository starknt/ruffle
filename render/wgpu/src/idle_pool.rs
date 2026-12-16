//! One byte budget across main/offscreen textures and mapped readback buffers.
//! Entries within an encoder are used in recorded order. Across submissions,
//! wait for queue completion before handing ownership to another operation.
use std::{
    any::Any,
    collections::BTreeMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};
const IDLE_SAMPLE_INTERVAL: Duration = Duration::from_secs(15);

#[derive(Clone)]
pub struct Budget(
    Arc<Mutex<State>>,
    Option<crate::resource_scheduler::ResourceScheduler>,
);
struct Item {
    pool: u64,
    kind: usize,
    bytes: u64,
    epoch: u64,
    value: Box<dyn Any + Send + Sync>,
    _ticket: Option<crate::resource_scheduler::CacheTicket>,
}
struct State {
    limit: Option<u64>,
    next: u64,
    epoch: u64,
    completed: Arc<AtomicU64>,
    last_sample: Instant,
    sampled_through: Option<u64>,
    cold_through: Option<u64>,
    items: BTreeMap<u64, Item>,
    by_pool: fnv::FnvHashMap<u64, Vec<u64>>,
    idle: [u64; 2],
    peak: [u64; 2],
    peak_total: u64,
}
impl std::fmt::Debug for Budget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Budget")
            .field(
                "idle",
                &self
                    .0
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .idle,
            )
            .finish()
    }
}
impl Budget {
    pub fn new(limit: Option<u64>) -> Self {
        Self(
            Arc::new(Mutex::new(State {
                limit,
                next: 0,
                epoch: 1,
                completed: Arc::default(),
                last_sample: Instant::now(),
                sampled_through: None,
                cold_through: None,
                items: Default::default(),
                by_pool: Default::default(),
                idle: [0; 2],
                peak: [0; 2],
                peak_total: 0,
            })),
            None,
        )
    }
    pub fn with_runtime(runtime: &crate::gpu_runtime::GpuRuntime) -> Self {
        let mut budget = Self::new(Some(runtime.config().idle_limit));
        budget.1 = Some(runtime.scheduler().clone());
        runtime.scheduler().register(
            crate::resource_scheduler::ReclaimClass::Idle,
            budget.0.clone(),
        );
        budget
    }
    pub fn contains(&self, key: u64) -> bool {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .by_pool
            .contains_key(&key)
    }
    pub fn limited(&self) -> bool {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .limit
            .is_some()
    }
    pub fn stock_delta(&self, kind: usize, add: u64, remove: u64) {
        let mut s = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        s.idle[kind] = s.idle[kind] - remove + add;
        s.peak[kind] = s.peak[kind].max(s.idle[kind]);
        s.peak_total = s.peak_total.max(s.idle.iter().sum());
    }
    pub fn key(&self) -> u64 {
        let mut s = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        s.next += 1;
        s.next
    }
    pub fn retire_with(&self, encoder: &crate::gpu_resources::CommandEncoder) {
        let mut s = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if s.limit.is_none() {
            return;
        }
        let epoch = s.epoch;
        s.epoch += 1;
        let complete = s.completed.clone();
        encoder.on_submitted_work_done(move || {
            complete.fetch_max(epoch, Ordering::Release);
        });
    }
    pub fn put<T: Send + Sync + 'static>(&self, pool: u64, kind: usize, bytes: u64, item: T) {
        let ticket = match &self.1 {
            Some(scheduler) => {
                use crate::resource_scheduler::ReclaimClass::Idle;
                // Returning one large MSAA attachment can otherwise evict
                // hundreds of smaller filter targets every frame. A large
                // texture may use free space, but cannot displace other items.
                let ticket = if kind == 0 && bytes > scheduler.limit(Idle) / 4 {
                    scheduler.admit_optional(Idle, bytes)
                } else {
                    scheduler.admit(Idle, bytes)
                };
                match ticket {
                    Some(ticket) => Some(ticket),
                    None => return,
                }
            }
            None => None,
        };
        let mut s = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if s.limit.is_some_and(|l| bytes > l) {
            return;
        }
        while s
            .limit
            .is_some_and(|l| s.idle.iter().sum::<u64>() + bytes > l)
        {
            let id = *s.items.first_key_value().unwrap().0;
            s.remove(id);
        }
        s.next += 1;
        let id = self.1.as_ref().map_or(s.next, |scheduler| scheduler.tick());
        let epoch = s.epoch;
        s.items.insert(
            id,
            Item {
                pool,
                kind,
                bytes,
                epoch,
                value: Box::new(item),
                _ticket: ticket,
            },
        );
        s.by_pool.entry(pool).or_default().push(id);
        s.idle[kind] += bytes;
        s.peak[kind] = s.peak[kind].max(s.idle[kind]);
        s.peak_total = s.peak_total.max(s.idle.iter().sum());
    }
    pub fn take<T: Send + Sync + 'static, C: Ord>(
        &self,
        pool: u64,
        cost: impl Fn(&T) -> Option<C>,
    ) -> Option<T> {
        let mut s = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let completed = s.completed.load(Ordering::Acquire);
        let id = s
            .by_pool
            .get(&pool)?
            .iter()
            .copied()
            .filter_map(|id| {
                let i = &s.items[&id];
                if s.limit.is_some() && i.epoch != s.epoch && i.epoch > completed {
                    return None;
                }
                cost(i.value.downcast_ref::<T>()?).map(|c| (c, id))
            })
            .min_by(|a, b| a.0.cmp(&b.0))?
            .1;
        s.remove(id).value.downcast().ok().map(|v| *v)
    }
    pub fn clear_pool(&self, pool: u64) {
        let mut s = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(ids) = s.by_pool.remove(&pool) {
            for id in ids {
                let i = s.items.remove(&id).unwrap();
                s.idle[i.kind] -= i.bytes;
            }
        }
    }
    pub fn end_frame(&self, now: Option<Instant>) -> ([u64; 2], [u64; 2], u64) {
        let mut s = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let released = now.and_then(|now| s.take_cold_return(now));
        let stats = (s.idle, s.peak, s.peak_total);
        drop(s);
        // Limit ordinary retirement to one resource per stage frame. Native
        // destructors and scheduler tickets can themselves acquire other locks.
        drop(released);
        stats
    }
}
impl State {
    fn take_cold_return(&mut self, now: Instant) -> Option<Item> {
        // Each return gets a fresh ID. Two observations establish a full idle
        // interval without reading a clock on each checkout or return.
        if now.saturating_duration_since(self.last_sample) >= IDLE_SAMPLE_INTERVAL {
            self.cold_through = self.sampled_through;
            self.sampled_through = self.items.last_key_value().map(|(&id, _)| id);
            self.last_sample = now;
        }
        let cutoff = self.cold_through?;
        let (&id, item) = self.items.first_key_value()?;
        (id <= cutoff && item.epoch <= self.completed.load(Ordering::Acquire))
            .then(|| self.remove(id))
    }

    fn remove(&mut self, id: u64) -> Item {
        let i = self.items.remove(&id).unwrap();
        let keys = self.by_pool.get_mut(&i.pool).unwrap();
        keys.swap_remove(keys.iter().position(|k| *k == id).unwrap());
        if keys.is_empty() {
            self.by_pool.remove(&i.pool);
        }
        self.idle[i.kind] -= i.bytes;
        i
    }
}
impl crate::resource_scheduler::Reclaim for Mutex<State> {
    fn oldest(&self) -> Option<u64> {
        self.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .items
            .first_key_value()
            .map(|(id, _)| *id)
    }
    fn try_trim(&self, before: u64) -> u64 {
        let Ok(mut state) = self.try_lock() else {
            return 0;
        };
        let Some((&id, item)) = state.items.first_key_value() else {
            return 0;
        };
        if id >= before || item.epoch > state.completed.load(Ordering::Acquire) {
            return 0;
        }
        let retired = state.remove(id);
        drop(state);
        retired.bytes
    }
    fn evict_oldest(&self) -> bool {
        let item = {
            let mut state = self
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state
                .items
                .first_key_value()
                .map(|(id, _)| *id)
                .map(|id| state.remove(id))
        };
        item.is_some()
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_large_attachment_uses_spare_space_without_flushing_smaller_targets() {
        use crate::resource_scheduler::{ReclaimClass::Idle, ResourceScheduler};
        let scheduler = ResourceScheduler::new(64, 0);
        let mut budget = Budget::new(Some(64));
        budget.1 = Some(scheduler.clone());
        scheduler.register(Idle, budget.0.clone());
        let small = budget.key();
        let large = budget.key();
        for i in 0..4u8 {
            budget.put(small, 0, 12, i);
        }
        budget.put(large, 0, 48, 42u8);
        assert_eq!(scheduler.bytes(Idle), 48);
        assert!(!budget.contains(large));
        for _ in 0..4 {
            assert!(budget.take(small, |_: &u8| Some(())).is_some());
        }
        budget.put(large, 0, 48, 42u8);
        assert_eq!(budget.take(large, |_: &u8| Some(())), Some(42));
        assert_eq!(scheduler.bytes(Idle), 0);
        // The normal LRU still admits a texture exactly at the threshold.
        for i in 0..5u8 {
            budget.put(small, 0, 16, i);
        }
        assert_eq!(scheduler.bytes(Idle), 64);
        assert!(budget.end_frame(None).2 <= 64);
        budget.clear_pool(small);
        assert_eq!(scheduler.bytes(Idle), 0);
    }

    #[test]
    fn joint_lru_and_submission_order() {
        let b = Budget::new(Some(8));
        let a = b.key();
        let r = b.key();
        b.put(a, 0, 4, 10u8);
        b.put(r, 1, 3, 20u8);
        assert_eq!(b.take(a, |_: &u8| Some(())), Some(10));
        b.put(a, 0, 4, 11u8);
        b.put(a, 0, 3, 12u8);
        assert_eq!(b.take(r, |_: &u8| Some(())), None);
        assert_eq!(b.end_frame(Some(Instant::now())).0, [7, 0]);
        b.0.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .epoch += 1;
        assert_eq!(b.take(a, |_: &u8| Some(())), None);
        b.0.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .completed
            .store(1, Ordering::Release);
        assert!(b.take(a, |_: &u8| Some(())).is_some());
        b.clear_pool(a);
        let (idle, _, peak) = b.end_frame(Some(Instant::now()));
        assert_eq!(idle, [0, 0]);
        assert!(peak <= 8);
    }

    #[test]
    fn cold_returns_decay_in_order_but_reborrowed_targets_stay_available() {
        let budget = Budget::new(Some(32));
        let start = Instant::now();
        let interval = IDLE_SAMPLE_INTERVAL;
        let cold = budget.key();
        let hot = budget.key();
        budget.put(cold, 0, 4, 1u8);
        budget.put(cold, 0, 4, 2u8);
        budget.put(hot, 0, 4, 3u8);
        {
            let mut state = budget.0.lock().unwrap();
            state.epoch += 1;
            state.completed.store(1, Ordering::Release);
        }
        assert_eq!(budget.end_frame(Some(start + interval)).0, [12, 0]);
        let reused = budget.take(hot, |_: &u8| Some(())).unwrap();
        budget.put(hot, 0, 4, reused);
        {
            let mut state = budget.0.lock().unwrap();
            state.epoch += 1;
            state.completed.store(2, Ordering::Release);
        }
        assert_eq!(budget.end_frame(Some(start + 2 * interval)).0, [8, 0]);
        assert_eq!(budget.end_frame(Some(start + 2 * interval)).0, [4, 0]);
        assert_eq!(budget.end_frame(Some(start + 2 * interval)).0, [4, 0]);
        assert!(budget.take(cold, |_: &u8| Some(())).is_none());
        assert_eq!(budget.take(hot, |_: &u8| Some(())), Some(3));
    }

    #[test]
    fn disabled_stage_decay_preserves_completed_idle_returns() {
        let budget = Budget::new(Some(32));
        let pool = budget.key();
        budget.put(pool, 0, 4, 1u8);
        budget.put(pool, 0, 4, 2u8);
        let start = Instant::now();
        budget
            .0
            .lock()
            .unwrap()
            .completed
            .store(1, Ordering::Release);
        budget.end_frame(Some(start + IDLE_SAMPLE_INTERVAL));
        assert_eq!(
            budget.end_frame(Some(start + 2 * IDLE_SAMPLE_INTERVAL)).0,
            [4, 0]
        );
        assert_eq!(budget.end_frame(None).0, [4, 0]);
        assert_eq!(budget.take(pool, |_: &u8| Some(())), Some(2));
    }

    #[test]
    fn cold_returns_wait_for_their_epoch_and_drop_outside_the_pool_lock() {
        use std::sync::{Weak, atomic::AtomicBool};
        struct Probe(Weak<Mutex<State>>, Arc<AtomicBool>);
        impl Drop for Probe {
            fn drop(&mut self) {
                if let Some(state) = self.0.upgrade() {
                    self.1.store(state.try_lock().is_ok(), Ordering::Relaxed);
                }
            }
        }
        let budget = Budget::new(Some(32));
        let dropped = Arc::new(AtomicBool::new(false));
        let pool = budget.key();
        budget.put(
            pool,
            1,
            8,
            Probe(Arc::downgrade(&budget.0), dropped.clone()),
        );
        let start = Instant::now();
        budget.0.lock().unwrap().epoch += 1;
        budget.end_frame(Some(start + IDLE_SAMPLE_INTERVAL));
        assert_eq!(
            budget.end_frame(Some(start + 2 * IDLE_SAMPLE_INTERVAL)).0,
            [0, 8]
        );
        assert!(!dropped.load(Ordering::Relaxed));
        budget
            .0
            .lock()
            .unwrap()
            .completed
            .store(1, Ordering::Release);
        assert_eq!(
            budget.end_frame(Some(start + 2 * IDLE_SAMPLE_INTERVAL)).0,
            [0, 0]
        );
        assert!(
            dropped.load(Ordering::Relaxed),
            "resource should drop with the pool unlocked"
        );
    }
    #[test]
    fn manual_trim_only_releases_completed_older_items() {
        use crate::resource_scheduler::Reclaim;
        let pool = Budget::new(Some(32));
        let key = pool.key();
        pool.put(key, 0, 8, 123u32);
        assert_eq!(pool.0.try_trim(u64::MAX), 0);
        pool.0.lock().unwrap().completed.store(1, Ordering::Release);
        assert_eq!(pool.0.try_trim(0), 0);
        let guard = pool.0.lock().unwrap();
        assert_eq!(pool.0.try_trim(u64::MAX), 0);
        drop(guard);
        assert_eq!(pool.0.try_trim(u64::MAX), 8);
        assert!(!pool.contains(key));
    }
}

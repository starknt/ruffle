//! Reconstructible native uploads. Only concrete native storage crosses a
//! reclamation boundary; public bitmap/GC handle traits remain thread confined.
use crate::capabilities::AdapterProfile;
use crate::resource_scheduler::{
    CacheTicket, EvictionOrder, Reclaim, ReclaimClass, ResourceScheduler,
};
use lru::LruCache;
use ruffle_memory::ContentId;
use ruffle_render::{bitmap::BitmapSymbol, profile::BitmapResidencyStats};
use std::{
    collections::HashMap,
    num::NonZeroUsize,
    sync::{Arc, Mutex, Weak},
    time::{Duration, Instant},
};

const ENTRY_LIMIT: NonZeroUsize = NonZeroUsize::new(4096).unwrap();

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ResidencyPolicy {
    Lru,
    Segmented,
}

impl ResidencyPolicy {
    pub(crate) fn select(profile: AdapterProfile, setting: Option<&std::ffi::OsStr>) -> Self {
        match setting {
            None if profile == AdapterProfile::Radeon780M => Self::Segmented,
            Some(v) if v == "segmented" => Self::Segmented,
            _ => Self::Lru,
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Lru => "lru",
            Self::Segmented => "segmented",
        }
    }
}

#[derive(Debug)]
struct Entry<T> {
    handle: Arc<T>,
    bytes: u64,
    touched: u64,
    frame: u64,
    _ticket: CacheTicket,
    observed: Option<Box<BitmapSymbol>>,
}
#[derive(Debug)]
struct Eviction<T> {
    handle: Weak<T>,
    frame: u64,
}
#[derive(Debug)]
struct State<T> {
    probation: LruCache<usize, Entry<T>>,
    protected: LruCache<usize, Entry<T>>,
    by_content: HashMap<ContentId, usize>,
    protected_limit: u64,
    last_frame_at: Option<Instant>,
    frame: u64,
    // A weak witness prevents address reuse without retaining the texture or its movie.
    evicted: Option<LruCache<BitmapSymbol, Eviction<T>>>,
    stats: BitmapResidencyStats,
}
#[derive(Debug)]
pub struct BitmapResidency<T: Send + Sync + 'static> {
    state: Arc<Mutex<State<T>>>,
    scheduler: ResourceScheduler,
    limit: u64,
    policy: ResidencyPolicy,
}
type SymbolView<'a> = Option<(&'a BitmapSymbol, Option<usize>)>;

impl<T: Send + Sync + 'static> BitmapResidency<T> {
    #[cfg(test)]
    pub fn new(limit: u64) -> Self {
        Self::with_scheduler(
            limit,
            ResourceScheduler::new(0, limit),
            ResidencyPolicy::Lru,
        )
    }
    pub(crate) fn with_runtime(
        runtime: &crate::gpu_runtime::GpuRuntime,
        limit: u64,
        policy: ResidencyPolicy,
    ) -> Self {
        Self::with_scheduler(limit, runtime.scheduler().clone(), policy)
    }
    fn with_scheduler(limit: u64, scheduler: ResourceScheduler, policy: ResidencyPolicy) -> Self {
        let state = Arc::new(Mutex::new(State {
            probation: LruCache::unbounded(),
            protected: LruCache::unbounded(),
            by_content: HashMap::new(),
            protected_limit: if policy == ResidencyPolicy::Segmented {
                limit - limit.div_ceil(4)
            } else {
                0
            },
            frame: 0,
            last_frame_at: None,
            evicted: None,
            stats: Default::default(),
        }));
        scheduler.register(ReclaimClass::Cache, state.clone());
        Self {
            state,
            scheduler,
            limit,
            policy,
        }
    }
    pub fn begin_frame(&self) {
        if self.policy == ResidencyPolicy::Segmented {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.frame = state.frame.wrapping_add(1);
            state.last_frame_at = Some(Instant::now());
        }
    }
    #[cfg(test)]
    fn retain(&self, handle: &Arc<T>, bytes: u64) {
        self.retain_view(handle, bytes, None);
    }
    #[cfg(test)]
    fn retain_symbol(&self, handle: &Arc<T>, bytes: u64, symbol: Option<&BitmapSymbol>) {
        self.retain_view(handle, bytes, symbol.map(|s| (s, None)));
    }

    pub fn lookup(&self, content: ContentId) -> Option<Arc<T>> {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let key = state.by_content.get(&content)?;
        let entry = state
            .probation
            .peek(key)
            .or_else(|| state.protected.peek(key))?;
        Some(entry.handle.clone())
    }

    pub fn retain_view(&self, handle: &Arc<T>, bytes: u64, symbol: SymbolView<'_>) {
        if bytes > self.limit {
            return;
        }
        let key = Arc::as_ptr(handle) as usize;
        let mut reservation = None;
        loop {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let tick = self.scheduler.tick();
            if state.touch(key, tick) {
                return;
            }
            if state.stats.retained_bytes > self.limit - bytes
                || state.stats.retained_entries == ENTRY_LIMIT.get()
            {
                let old = state.evict();
                drop(state);
                drop(old);
                continue;
            }
            if let Some(ticket) = reservation.take() {
                let promote = symbol
                    .and_then(|(id, previous)| {
                        let history = state.evicted.as_mut()?;
                        let witness = history.peek(id)?;
                        let address = witness.handle.as_ptr() as usize;
                        if address != key && previous != Some(address) {
                            return None;
                        }
                        history.pop(id)
                    })
                    .is_some_and(|witness| witness.frame != state.frame);
                let entry = Entry {
                    handle: handle.clone(),
                    bytes,
                    touched: tick,
                    frame: state.frame,
                    _ticket: ticket,
                    observed: symbol.map(|(s, _)| Box::new(*s)),
                };
                if let Some((observed, _)) = symbol {
                    state.by_content.insert(observed.content, key);
                }
                if promote && state.can_protect(&entry) {
                    state.protect(key, entry);
                } else {
                    state.probation.put(key, entry);
                }
                state.stats.insertions += 1;
                state.stats.retained_bytes += bytes;
                state.stats.retained_entries += 1;
                return;
            }
            drop(state);
            // Admission can reclaim from this very cache. Recheck both the entry
            // and the local limit after admission, before installing the ticket.
            reservation = self.scheduler.admit(ReclaimClass::Cache, bytes);
            if reservation.is_none() {
                return;
            }
        }
    }
    pub fn was_evicted(&self, symbol: &BitmapSymbol, preceding_view: usize) -> bool {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state
            .evicted
            .as_ref()
            .and_then(|history| history.peek(symbol))
            .is_some_and(|witness| witness.handle.as_ptr() as usize == preceding_view)
    }
    pub fn invalidate_observation(&self, symbol: &BitmapSymbol, handle: usize) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.forget_content(symbol.content, handle);
        if let Some(mut entry) = state.protected.pop(&handle) {
            state.stats.protected_bytes -= entry.bytes;
            entry.observed = None;
            entry.touched = self.scheduler.tick();
            state.probation.put(handle, entry);
        } else if let Some(entry) = state.probation.peek_mut(&handle) {
            entry.observed = None;
        }
        if let Some(history) = &mut state.evicted
            && history
                .peek(symbol)
                .is_some_and(|witness| witness.handle.as_ptr() as usize == handle)
        {
            history.pop(symbol);
        }
    }
    pub fn stats(&self) -> BitmapResidencyStats {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .stats
    }
}

impl<T> State<T> {
    fn forget_content(&mut self, content: ContentId, handle: usize) {
        if self.by_content.get(&content) == Some(&handle) {
            self.by_content.remove(&content);
        }
    }

    fn can_protect(&self, entry: &Entry<T>) -> bool {
        self.protected_limit != 0 && entry.bytes <= self.protected_limit && entry.observed.is_some()
    }
    fn touch(&mut self, key: usize, tick: u64) -> bool {
        if let Some(entry) = self.protected.get_mut(&key) {
            entry.frame = self.frame;
            entry.touched = tick;
        } else if let Some(entry) = self.probation.get_mut(&key) {
            let promote = entry.frame != self.frame
                && entry.observed.is_some()
                && self.protected_limit != 0
                && entry.bytes <= self.protected_limit;
            entry.frame = self.frame;
            entry.touched = tick;
            if promote {
                let entry = self.probation.pop(&key).unwrap();
                self.protect(key, entry);
            }
        } else {
            return false;
        }
        self.stats.hits += 1;
        true
    }
    fn protect(&mut self, key: usize, entry: Entry<T>) {
        // Demotion transfers ownership of the same ticket and GPU allocation.
        while self.stats.protected_bytes > self.protected_limit - entry.bytes {
            let (key, mut old) = self.protected.pop_lru().unwrap();
            self.stats.protected_bytes -= old.bytes;
            old.touched = entry.touched;
            self.probation.put(key, old);
        }
        self.stats.protected_bytes += entry.bytes;
        self.stats.promotions += 1;
        self.protected.put(key, entry);
    }
    // The two-second window bounds the influence of a hidden renderer. The
    // frame window also ages old artwork while another scene is rendering.
    fn victim(&self) -> Option<(bool, EvictionOrder)> {
        let cold = self.probation.peek_lru().map(|(_, e)| e.touched);
        let Some((_, hot)) = self.protected.peek_lru() else {
            return cold.map(|tick| (false, EvictionOrder::Normal(tick)));
        };
        let recent = self.frame.wrapping_sub(hot.frame) <= 120
            && self
                .last_frame_at
                .is_some_and(|t| t.elapsed() < Duration::from_secs(2));
        if let Some(tick) = cold
            && (recent || tick <= hot.touched)
        {
            return Some((false, EvictionOrder::Normal(tick)));
        }
        let order = if recent {
            EvictionOrder::RecentlyReused(hot.touched)
        } else {
            EvictionOrder::Normal(hot.touched)
        };
        Some((true, order))
    }
    fn evict(&mut self) -> Option<Entry<T>> {
        let (protected, _) = self.victim()?;
        let (_, entry) = if protected {
            let old = self.protected.pop_lru()?;
            self.stats.protected_bytes -= old.1.bytes;
            old
        } else {
            self.probation.pop_lru()?
        };
        Some(self.retire(entry))
    }

    fn trim(&mut self, before: u64) -> Option<Entry<T>> {
        // A recorded draw can pin the LRU tail. Leave its order intact and
        // consider the remaining cold prefix (at most ENTRY_LIMIT entries).
        for protected in [false, true] {
            let entries = if protected {
                &mut self.protected
            } else {
                &mut self.probation
            };
            let key = entries
                .iter()
                .rev()
                .take_while(|(_, e)| e.touched < before)
                .find_map(|(key, e)| (Arc::strong_count(&e.handle) == 1).then_some(*key));
            if let Some(key) = key {
                let entry = entries.pop(&key)?;
                if protected {
                    self.stats.protected_bytes -= entry.bytes;
                }
                return Some(self.retire(entry));
            }
        }
        None
    }

    fn retire(&mut self, entry: Entry<T>) -> Entry<T> {
        self.stats.retained_bytes -= entry.bytes;
        self.stats.retained_entries -= 1;
        self.stats.evictions += 1;
        if let Some(symbol) = entry.observed.as_deref() {
            self.forget_content(symbol.content, Arc::as_ptr(&entry.handle) as usize);
            self.evicted
                .get_or_insert_with(|| LruCache::new(ENTRY_LIMIT))
                .put(
                    *symbol,
                    Eviction {
                        handle: Arc::downgrade(&entry.handle),
                        frame: entry.frame,
                    },
                );
        }
        entry
    }
}
impl<T: Send + Sync> Reclaim for Mutex<State<T>> {
    fn try_trim(&self, before: u64) -> u64 {
        // Releasing the last view may re-enter the resource scheduler.
        let retired = self
            .try_lock()
            .ok()
            .and_then(|mut state| state.trim(before));
        retired.map_or(0, |entry| entry.bytes)
    }

    fn oldest(&self) -> Option<u64> {
        self.eviction_order().map(|order| match order {
            EvictionOrder::Normal(tick) | EvictionOrder::RecentlyReused(tick) => tick,
        })
    }
    fn eviction_order(&self) -> Option<EvictionOrder> {
        self.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .victim()
            .map(|(_, order)| order)
    }
    fn evict_oldest(&self) -> bool {
        // Drop the cache ticket and possibly the GPU allocation after releasing the lock.
        let old = self
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .evict();
        old.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[derive(Debug)]
    struct Image;
    fn image() -> Arc<Image> {
        Arc::new(Image)
    }

    #[test]
    fn trim_skips_live_and_new_views_without_hiding_other_cold_uploads() {
        let cache = BitmapResidency::new(256);
        let command = image();
        cache.retain(&command, 16);
        let stale = image();
        let weak = Arc::downgrade(&stale);
        cache.retain(&stale, 64);
        drop(stale);
        let touched = image();
        cache.retain(&touched, 32);
        let before = cache.scheduler.tick();
        cache.retain(&touched, 32);
        drop(touched);
        cache.retain(&image(), 8);
        assert_eq!(cache.scheduler.trim_one(before), 64);
        assert!(weak.upgrade().is_none());
        assert_eq!(cache.scheduler.trim_one(before), 0);
        assert_eq!(cache.scheduler.bytes(ReclaimClass::Cache), 56);
        assert_eq!(cache.stats().retained_entries, 3);
        drop(command);
        assert_eq!(cache.scheduler.trim_one(before), 16);
        assert_eq!(cache.stats().evictions, 2);
    }

    #[test]
    fn reupload_requires_a_matching_evicted_symbol_on_this_device() {
        use ruffle_render::bitmap::BitmapSymbol;
        let key = BitmapSymbol {
            id: ruffle_memory::SymbolId {
                movie_id: 1,
                character_id: 2,
            },
            content: ruffle_memory::ContentId([3; 32]),
        };
        let changed = BitmapSymbol {
            content: ruffle_memory::ContentId([4; 32]),
            ..key
        };
        let cache = BitmapResidency::new(4);
        let first = image();
        let previous = Arc::as_ptr(&first) as usize;
        cache.retain_symbol(&first, 4, Some(&key));
        assert!(!cache.was_evicted(&key, previous));
        cache.retain(&image(), 4);
        assert!(cache.was_evicted(&key, previous));
        assert!(!cache.was_evicted(&changed, previous));
        assert!(!cache.was_evicted(
            &BitmapSymbol {
                id: ruffle_memory::SymbolId {
                    movie_id: 9,
                    ..key.id
                },
                ..key
            },
            previous
        ));
        assert!(!BitmapResidency::<Image>::new(4).was_evicted(&key, previous));
        // The evicted handle can still be owned by a recorded draw. Re-admitting
        // it cancels the eviction witness even though no upload takes place.
        cache.retain_symbol(&first, 4, Some(&key));
        assert!(!cache.was_evicted(&key, previous));
    }

    #[test]
    fn budget_evicts_the_oldest_upload_without_invalidating_a_recorded_draw() {
        let cache = BitmapResidency::new(8);
        let first = image();
        let second = image();
        let third = image();
        let second_weak = Arc::downgrade(&second);
        cache.retain(&first, 4);
        cache.retain(&second, 4);
        cache.retain(&first, 4); // First is now most recently drawn.
        cache.retain(&third, 4);
        assert_eq!(cache.stats().retained_bytes, 8);
        assert_eq!(cache.stats().retained_entries, 2);
        assert_eq!(cache.stats().evictions, 1);
        assert!(
            second_weak.upgrade().is_some(),
            "a recorded draw still owns second"
        );
        drop(second);
        assert!(second_weak.upgrade().is_none());
        let first_weak = Arc::downgrade(&first);
        drop(first);
        assert!(first_weak.upgrade().is_some());
        cache.retain(&image(), 9);
        assert!(
            first_weak.upgrade().is_some(),
            "oversized entry must not evict useful uploads"
        );
        assert_eq!(cache.stats().retained_bytes, 8);
        drop(cache);
        assert!(first_weak.upgrade().is_none());
    }

    fn symbol(character_id: u16) -> BitmapSymbol {
        BitmapSymbol {
            id: ruffle_memory::SymbolId {
                movie_id: 1,
                character_id,
            },
            content: ruffle_memory::ContentId([3; 32]),
        }
    }

    #[test]
    fn content_lookup_is_local_and_does_not_pin_evicted_uploads() {
        let cache = BitmapResidency::new(4);
        let other = BitmapResidency::<Image>::new(4);
        let original = symbol(1);
        let handle = image();
        let weak = Arc::downgrade(&handle);
        cache.retain_symbol(&handle, 4, Some(&original));
        assert!(Arc::ptr_eq(
            &cache.lookup(original.content).unwrap(),
            &handle
        ));
        assert!(other.lookup(original.content).is_none());
        assert!(cache.lookup(ruffle_memory::ContentId([4; 32])).is_none());
        assert_eq!(cache.stats().retained_bytes, 4);
        drop(handle);
        cache.retain(&image(), 4);
        assert!(weak.upgrade().is_none());
        assert!(cache.lookup(original.content).is_none());
        cache.retain_symbol(&image(), 8, Some(&original));
        assert!(cache.lookup(original.content).is_none());
    }

    #[test]
    fn replacing_a_duplicate_and_invalidating_a_protected_view_are_independent() {
        let cache = BitmapResidency::with_scheduler(
            8,
            ResourceScheduler::new(0, 8),
            ResidencyPolicy::Segmented,
        );
        let first = image();
        let second = image();
        let original = symbol(1);
        let mut reload = original;
        reload.id.movie_id += 1;
        cache.retain_symbol(&first, 4, Some(&original));
        cache.retain_symbol(&second, 4, Some(&reload));
        cache.begin_frame();
        cache.retain_symbol(&second, 4, Some(&reload));
        cache.retain(&image(), 4);
        assert!(Arc::ptr_eq(
            &cache.lookup(original.content).unwrap(),
            &second
        ));
        cache.invalidate_observation(&reload, Arc::as_ptr(&second) as usize);
        assert!(cache.lookup(original.content).is_none());
        assert_eq!(cache.stats().protected_bytes, 0);
        assert_eq!(cache.stats().retained_bytes, 8);
    }

    #[test]
    fn trim_respects_a_busy_owner_and_refunds_protected_entries_once() {
        let cache = BitmapResidency::with_scheduler(
            16,
            ResourceScheduler::new(0, 16),
            ResidencyPolicy::Segmented,
        );
        let handle = image();
        let key = symbol(1);
        let id = Arc::as_ptr(&handle) as usize;
        cache.retain_symbol(&handle, 4, Some(&key));
        cache.begin_frame();
        cache.retain_symbol(&handle, 4, Some(&key));
        let before = cache.scheduler.tick();
        assert_eq!(cache.stats().protected_bytes, 4);
        drop(handle);
        {
            let _guard = cache.state.lock().unwrap();
            assert_eq!(cache.scheduler.trim_one(before), 0);
        }
        assert_eq!(cache.scheduler.trim_one(before), 4);
        assert!(cache.was_evicted(&key, id));
        assert_eq!(cache.stats().protected_bytes, 0);
        assert_eq!(cache.stats().retained_bytes, 0);
        assert_eq!(cache.scheduler.bytes(ReclaimClass::Cache), 0);
        assert_eq!(cache.scheduler.trim_one(before), 0);
    }

    #[test]
    fn segmented_protects_only_immutable_symbols_reused_across_frames() {
        let cache = BitmapResidency::with_scheduler(
            16,
            ResourceScheduler::new(0, 16),
            ResidencyPolicy::Segmented,
        );
        let hot = image();
        let same_frame = image();
        let hot_weak = Arc::downgrade(&hot);
        let cold_weak = Arc::downgrade(&same_frame);
        cache.retain_view(&hot, 4, Some((&symbol(1), None)));
        cache.begin_frame();
        cache.retain_view(&hot, 4, Some((&symbol(1), None)));
        cache.retain_view(&same_frame, 4, Some((&symbol(2), None)));
        cache.retain_view(&same_frame, 4, Some((&symbol(2), None)));
        drop((hot, same_frame));
        for _ in 0..8 {
            cache.retain(&image(), 4);
        }
        assert!(
            hot_weak.upgrade().is_some(),
            "cold scan evicted a cross-frame symbol"
        );
        assert!(cold_weak.upgrade().is_none());
        assert_eq!(cache.stats().retained_bytes, 16);
        let hot = hot_weak.upgrade().unwrap();
        cache.invalidate_observation(&symbol(1), Arc::as_ptr(&hot) as usize);
        drop(hot);
        for _ in 0..8 {
            cache.retain(&image(), 4);
        }
        assert!(
            hot_weak.upgrade().is_none(),
            "mutable image retained protected status"
        );
    }

    #[test]
    fn segmented_recognizes_only_the_previous_evicted_version() {
        let cache = BitmapResidency::with_scheduler(
            12,
            ResourceScheduler::new(0, 12),
            ResidencyPolicy::Segmented,
        );
        let previous = image();
        let previous_weak = Arc::downgrade(&previous);
        cache.retain_view(&previous, 4, Some((&symbol(3), None)));
        drop(previous);
        for _ in 0..3 {
            cache.retain(&image(), 4);
        }
        assert!(previous_weak.upgrade().is_none());
        cache.begin_frame();
        let replacement = image();
        let weak = Arc::downgrade(&replacement);
        cache.retain_view(
            &replacement,
            4,
            Some((&symbol(3), Some(previous_weak.as_ptr() as usize))),
        );
        drop(replacement);
        for _ in 0..4 {
            cache.retain(&image(), 4);
        }
        assert!(
            weak.upgrade().is_some(),
            "confirmed reupload was immediately evicted again"
        );
        let unknown = image();
        let unknown_weak = Arc::downgrade(&unknown);
        cache.retain_view(
            &unknown,
            4,
            Some((&symbol(4), Some(previous_weak.as_ptr() as usize))),
        );
        drop(unknown);
        for _ in 0..4 {
            cache.retain(&image(), 4);
        }
        assert!(unknown_weak.upgrade().is_none());
    }

    #[test]
    fn segmented_demotes_to_the_shared_budget_and_releases_every_ticket() {
        let scheduler = ResourceScheduler::new(0, 24);
        let cache =
            BitmapResidency::with_scheduler(16, scheduler.clone(), ResidencyPolicy::Segmented);
        let items: Vec<_> = (0..4).map(|_| image()).collect();
        for (i, item) in items.iter().enumerate() {
            cache.retain_view(item, 4, Some((&symbol(i as u16), None)));
        }
        cache.begin_frame();
        for (i, item) in items.iter().enumerate() {
            cache.retain_view(item, 4, Some((&symbol(i as u16), None)));
        }
        let stats = cache.stats();
        assert_eq!(
            (
                stats.promotions,
                stats.protected_bytes,
                stats.retained_bytes
            ),
            (4, 12, 16)
        );
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for _ in 0..256 {
                        cache.retain(&image(), 4);
                        assert!(cache.stats().retained_bytes <= 16);
                    }
                });
            }
        });
        scheduler.reclaim();
        assert_eq!(scheduler.bytes(ReclaimClass::Cache), 0);
        assert_eq!(cache.stats().protected_bytes, 0);
        assert_eq!(cache.stats().retained_entries, 0);
        assert_eq!(Arc::strong_count(&items[0]), 1);
    }

    #[test]
    fn shared_cache_retains_recent_cross_frame_images_during_other_cache_churn() {
        struct Other(Mutex<Option<(u64, CacheTicket)>>);
        impl Reclaim for Other {
            fn oldest(&self) -> Option<u64> {
                self.0.lock().unwrap().as_ref().map(|e| e.0)
            }
            fn evict_oldest(&self) -> bool {
                self.0.lock().unwrap().take().is_some()
            }
        }
        let scheduler = ResourceScheduler::new(0, 16);
        let bitmaps =
            BitmapResidency::with_scheduler(16, scheduler.clone(), ResidencyPolicy::Segmented);
        let a = image();
        let b = image();
        for _ in 0..2 {
            bitmaps.begin_frame();
            bitmaps.retain_view(&a, 4, Some((&symbol(1), None)));
            bitmaps.retain_view(&b, 4, Some((&symbol(2), None)));
        }
        let holder = |n| {
            let ticket = scheduler.admit(ReclaimClass::Cache, n).unwrap();
            let cache = Arc::new(Other(Mutex::new(Some((scheduler.tick(), ticket)))));
            scheduler.register(ReclaimClass::Cache, cache.clone());
            cache
        };
        let other = holder(8);
        let weak = Arc::downgrade(&a);
        drop(a);
        bitmaps.retain(&image(), 4);
        assert!(
            weak.upgrade().is_some(),
            "global admission evicted a proven cyclic upload"
        );
        assert!(other.oldest().is_none());
        assert!(scheduler.bytes(ReclaimClass::Cache) <= 16);
        for _ in 0..240 {
            bitmaps.begin_frame();
        }
        let newer = holder(4);
        assert!(scheduler.evict_one(ReclaimClass::Cache));
        assert!(
            weak.upgrade().is_none(),
            "stale scene kept priority over newer customers"
        );
        assert!(newer.oldest().is_some());
    }

    #[test]
    fn a_hidden_renderer_loses_priority_without_advancing_its_frame_epoch() {
        let cache = BitmapResidency::with_scheduler(
            16,
            ResourceScheduler::new(0, 16),
            ResidencyPolicy::Segmented,
        );
        let current = image();
        for _ in 0..2 {
            cache.begin_frame();
            cache.retain_view(&current, 4, Some((&symbol(1), None)));
        }
        assert!(matches!(
            cache.state.eviction_order(),
            Some(EvictionOrder::RecentlyReused(_))
        ));
        cache.state.lock().unwrap().last_frame_at =
            Instant::now().checked_sub(Duration::from_secs(3));
        assert!(matches!(
            cache.state.eviction_order(),
            Some(EvictionOrder::Normal(_))
        ));
    }

    #[test]
    fn tiny_images_also_have_a_bounded_entry_count() {
        let cache = BitmapResidency::new(u64::MAX);
        for _ in 0..5000 {
            cache.retain(&image(), 4);
        }
        assert_eq!(cache.stats().retained_entries, 4096);
        assert_eq!(cache.stats().retained_bytes, 4096 * 4);
        assert_eq!(cache.stats().evictions, 904);
    }
}

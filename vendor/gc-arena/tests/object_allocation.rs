use gc_arena::{Arena, Gc, GcWeak, ObjectAllocator, Rootable};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

#[derive(Default)]
struct Counts {
    allocations: AtomicUsize,
    frees: AtomicUsize,
    live_bytes: AtomicUsize,
}

// SAFETY: the layout and pointer are forwarded unchanged to System. Atomic
// counters track this allocator instance and do not allocate or unwind.
unsafe impl GlobalAlloc for Counts {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            self.allocations.fetch_add(1, Relaxed);
            self.live_bytes.fetch_add(layout.size(), Relaxed);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        self.frees.fetch_add(1, Relaxed);
        self.live_bytes.fetch_sub(layout.size(), Relaxed);
        unsafe { System.dealloc(ptr, layout) };
    }
}

#[test]
fn arena_returns_swept_weak_and_root_objects_to_their_allocator() {
    static COUNTS: Counts = Counts {
        allocations: AtomicUsize::new(0),
        frees: AtomicUsize::new(0),
        live_bytes: AtomicUsize::new(0),
    };
    let backing = ObjectAllocator::custom(&COUNTS);
    let mut arena =
        Arena::<Rootable![(Gc<'_, u64>, Option<GcWeak<'_, [u8; 704]>>)]>::new_in(backing, |mc| {
            let weak = Gc::downgrade(Gc::new(mc, [0; 704]));
            Gc::new(mc, [0_u8; 32]);
            (Gc::new(mc, 17), Some(weak))
        });
    assert_eq!(COUNTS.allocations.load(Relaxed), 3);
    arena.finish_cycle();
    assert_eq!(COUNTS.frees.load(Relaxed), 1);
    arena.mutate_root(|_, (root, weak)| {
        assert_eq!(**root, 17);
        assert!(weak.take().unwrap().is_dropped());
    });
    arena.finish_cycle();
    assert_eq!(COUNTS.frees.load(Relaxed), 2);
    drop(arena);
    assert_eq!(COUNTS.frees.load(Relaxed), 3);
    assert_eq!(COUNTS.live_bytes.load(Relaxed), 0);

    let failed = std::panic::catch_unwind(|| {
        Arena::<Rootable![()]>::new_in(ObjectAllocator::custom(&COUNTS), |mc| {
            Gc::new(mc, 71u8);
            panic!("stop during root construction");
        });
    });
    assert!(failed.is_err());
    assert_eq!(COUNTS.frees.load(Relaxed), 4);
    assert_eq!(COUNTS.live_bytes.load(Relaxed), 0);

    let rejected = Arena::<Rootable![()]>::try_new_in(backing, |mc| {
        Gc::new(mc, [3u8; 704]);
        Err("root rejected")
    });
    assert!(matches!(rejected, Err("root rejected")));
    assert_eq!(COUNTS.frees.load(Relaxed), 5);
    assert_eq!(COUNTS.live_bytes.load(Relaxed), 0);
}

#[test]
fn sweep_byte_populations_match_the_backing_allocator_layouts() {
    #[repr(align(256))]
    struct Aligned(u8);
    gc_arena::static_collect!(Aligned);
    static COUNTS: Counts = Counts {
        allocations: AtomicUsize::new(0),
        frees: AtomicUsize::new(0),
        live_bytes: AtomicUsize::new(0),
    };

    let mut arena = Arena::<Rootable![(Gc<'_, u8>, GcWeak<'_, Aligned>)]>::new_in(
        ObjectAllocator::custom(&COUNTS),
        |mc| (Gc::new(mc, 1), Gc::downgrade(Gc::new(mc, Aligned(2)))),
    );
    let retained_layouts = COUNTS.live_bytes.load(Relaxed);
    arena.mutate(|mc, _| {
        for _ in 0..128 {
            Gc::new(mc, [3u8; 31]);
        }
    });
    arena.finish_marking().unwrap().start_sweeping();
    let before = COUNTS.live_bytes.load(Relaxed);
    arena.mutate(|mc, _| assert_eq!(Gc::new(mc, Aligned(4)).0, 4));
    let first_layout = COUNTS.live_bytes.load(Relaxed) - before;
    assert!(first_layout >= std::mem::size_of::<Aligned>());
    assert!(!arena.finish_cycle_until(|| true));
    let halfway = COUNTS.live_bytes.load(Relaxed);
    arena.mutate(|mc, _| {
        Gc::new(mc, 5u8);
    });
    let born_layouts = first_layout + (COUNTS.live_bytes.load(Relaxed) - halfway);

    arena.finish_cycle();
    let cycle = arena.metrics().last_completed_cycle();
    assert_eq!(cycle.allocated_during_sweep_bytes, born_layouts);
    assert_eq!(cycle.bytes - born_layouts, retained_layouts);
    assert_eq!(cycle.bytes, COUNTS.live_bytes.load(Relaxed));
    arena.mutate(|_, (_, weak)| assert!(weak.is_dropped()));
    arena.finish_cycle();
    let next = arena.metrics().last_completed_cycle();
    assert_eq!(
        (next.allocated_during_sweep_bytes, next.bytes),
        (0, retained_layouts)
    );
    assert_eq!(next.bytes, COUNTS.live_bytes.load(Relaxed));
    drop(arena);
    assert_eq!(COUNTS.live_bytes.load(Relaxed), 0);
}

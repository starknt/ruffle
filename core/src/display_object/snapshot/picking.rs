//! Reuse the exact leaf-to-stage calculation for siblings during one mouse pick.
use super::super::{DisplayObject, TDisplayObject};
use ruffle_render::matrix::Matrix;
use std::cell::Cell;

const SLOTS: usize = 512;

#[derive(Clone, Copy, PartialEq, Eq)]
struct Key {
    pick: u64,
    revision: u64,
    parent: usize,
    linear: [u32; 4],
    translation: [i32; 2],
}

thread_local! {
    static NEXT_PICK: Cell<u64> = const { Cell::new(0) };
    static CURRENT_PICK: Cell<u64> = const { Cell::new(0) };
    static ENTRIES: Box<[Cell<Option<(Key, Matrix)>>]> =
        (0..SLOTS).map(|_| Cell::new(None)).collect();
}

pub(crate) fn with_pick_transforms<R>(enabled: bool, pick: impl FnOnce() -> R) -> R {
    let previous = CURRENT_PICK.get();
    if !enabled && previous == 0 {
        return pick();
    }
    struct Restore(u64);
    impl Drop for Restore {
        fn drop(&mut self) {
            CURRENT_PICK.set(self.0);
        }
    }
    let _restore = Restore(previous);
    CURRENT_PICK.set(if enabled {
        let next = NEXT_PICK
            .get()
            .checked_add(1)
            .expect("mouse pick ID exhausted");
        NEXT_PICK.set(next);
        next
    } else {
        0
    });
    pick()
}

pub(in crate::display_object) fn world(
    parent: Option<DisplayObject<'_>>,
    local: Matrix,
    calculate: impl FnOnce() -> Matrix,
) -> Matrix {
    let pick = CURRENT_PICK.get();
    if pick == 0 {
        return calculate();
    }
    let Some(parent) = parent.filter(|p| p.as_stage().is_none()) else {
        return calculate();
    };
    // A pick runs inside one arena mutation. Its parent addresses stay live
    // until it returns; a later pick gets a fresh ID, even on the same thread.
    let key = Key {
        pick,
        revision: super::bounds::transform_clock(),
        parent: parent.as_ptr().addr(),
        linear: [local.a, local.b, local.c, local.d].map(f32::to_bits),
        translation: [local.tx.get(), local.ty.get()],
    };
    let index = ((key.parent >> 4)
        ^ (key.translation[0] as usize).rotate_left(3)
        ^ key.translation[1] as usize)
        & (SLOTS - 1);
    ENTRIES.with(|entries| {
        let entry = &entries[index];
        if let Some((stored, result)) = entry.get()
            && key == stored
        {
            ruffle_render::profile::work(|w| w.mouse_pick_world_hits += 1);
            return result;
        }
        ruffle_render::profile::work(|w| w.mouse_pick_world_misses += 1);
        let result = calculate();
        entry.set(Some((key, result)));
        result
    })
}

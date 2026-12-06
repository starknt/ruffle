use super::{Avm2Object, FrameNumber};
use gc_arena::Collect;

type Slot<'gc> = Option<Avm2Object<'gc>>;

#[derive(Clone, Collect, Default)]
#[collect(no_drop)]
pub(super) struct FrameScripts<'gc>(Vec<Slot<'gc>>);

impl<'gc> FrameScripts<'gc> {
    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub(super) fn get(&self, frame: FrameNumber) -> Slot<'gc> {
        self.0.get(usize::from(frame)).copied().flatten()
    }

    pub(super) fn insert(&mut self, frame: FrameNumber, callback: Avm2Object<'gc>) {
        let index = usize::from(frame);
        if index >= self.0.len() {
            self.0.resize(index + 1, None);
        }
        self.0[index] = Some(callback);
    }

    pub(super) fn remove(&mut self, frame: FrameNumber) {
        let index = usize::from(frame);
        if self.0.get_mut(index).and_then(Option::take).is_none() || index + 1 != self.0.len() {
            return;
        }
        // GC traces every slot in the logical length. Keep reusable capacity
        // while other callbacks are registered, then release the whole table.
        if let Some(last) = self.0.iter().rposition(Option::is_some) {
            self.0.truncate(last + 1);
        } else {
            self.0 = Vec::new();
        }
    }

    #[cfg(any(test, feature = "lifecycle_counts"))]
    pub(super) fn trace_slots(&self) -> usize {
        self.0.len()
    }

    #[cfg(any(test, feature = "lifecycle_counts"))]
    pub(super) fn backing_bytes(&self) -> usize {
        self.0.capacity() * size_of::<Slot<'gc>>()
    }
}

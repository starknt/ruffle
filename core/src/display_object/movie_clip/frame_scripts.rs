use super::{Avm2Object, FrameNumber};
use gc_arena::Collect;
use hashbrown::HashMap;

type Slot<'gc> = Option<Avm2Object<'gc>>;
type Pair<'gc> = [(FrameNumber, Slot<'gc>); 2];
type Entry<'gc> = (FrameNumber, Avm2Object<'gc>);

// Separate thresholds keep toggling a frame near the boundary from
// repeatedly rebuilding the table.
const DENSE_SPAN_PER_CALLBACK: usize = 2;
const SPARSE_SPAN_PER_CALLBACK: usize = 4;

#[derive(Clone, Collect)]
#[collect(no_drop)]
pub(super) struct Sparse<'gc> {
    entries: HashMap<FrameNumber, Avm2Object<'gc>>,
    // Check whether a dense layout now fits only after substantial growth.
    next_density_check: usize,
}

#[derive(Clone, Collect)]
#[collect(no_drop)]
pub(super) struct Indexed<'gc> {
    slots: Vec<Slot<'gc>>,
    used: usize,
}

impl<'gc> Indexed<'gc> {
    fn entries(&self) -> Vec<Entry<'gc>> {
        let mut entries = Vec::with_capacity(self.used);
        for (i, value) in self.slots.iter().enumerate() {
            if let Some(callback) = value {
                entries.push((i as FrameNumber, *callback));
            }
        }
        entries
    }
}

#[derive(Clone, Collect, Default)]
#[collect(no_drop)]
pub(super) enum FrameScripts<'gc> {
    #[default]
    Empty,
    One(FrameNumber, Avm2Object<'gc>),
    Two(Box<Pair<'gc>>),
    // All table headers are out of line so empty timelines keep their original size.
    Sparse(Box<Sparse<'gc>>),
    Indexed(Box<Indexed<'gc>>),
}

impl<'gc> FrameScripts<'gc> {
    pub(super) fn is_empty(&self) -> bool {
        matches!(self, Self::Empty)
    }

    #[inline]
    pub(super) fn get(&self, frame: FrameNumber) -> Slot<'gc> {
        match self {
            Self::Empty => None,
            Self::One(only, callback) => (*only == frame).then_some(*callback),
            Self::Two(pair) => pair
                .iter()
                .find(|(number, _)| *number == frame)
                .and_then(|(_, callback)| *callback),
            Self::Sparse(table) => table.entries.get(&frame).copied(),
            Self::Indexed(table) => table.slots.get(usize::from(frame)).copied().flatten(),
        }
    }

    fn from_entries(entries: Vec<Entry<'gc>>) -> Self {
        let Some(last) = entries.iter().map(|e| e.0).max() else {
            return Self::Empty;
        };
        let span = usize::from(last) + 1;
        let used = entries.len();
        if span > used * DENSE_SPAN_PER_CALLBACK {
            #[cfg(feature = "lifecycle_counts")]
            ruffle_render::profile::lifecycle::add(
                ruffle_render::profile::lifecycle::Count::FrameScriptSparseTables,
                1,
            );
            return Self::Sparse(Box::new(Sparse {
                entries: entries.into_iter().collect(),
                next_density_check: (used * 2).max(8),
            }));
        }
        let mut slots = vec![None; span];
        for (frame, callback) in entries {
            slots[usize::from(frame)] = Some(callback);
        }
        #[cfg(feature = "lifecycle_counts")]
        ruffle_render::profile::lifecycle::add(
            ruffle_render::profile::lifecycle::Count::FrameScriptIndexedTables,
            1,
        );
        Self::Indexed(Box::new(Indexed { slots, used }))
    }

    pub(super) fn insert(&mut self, frame: FrameNumber, callback: Avm2Object<'gc>) {
        match self {
            Self::Empty => *self = Self::One(frame, callback),
            Self::One(only, previous) if *only == frame => *previous = callback,
            Self::One(only, previous) => {
                *self = Self::Two(Box::new([
                    (*only, Some(*previous)),
                    (frame, Some(callback)),
                ]));
                #[cfg(feature = "lifecycle_counts")]
                ruffle_render::profile::lifecycle::add(
                    ruffle_render::profile::lifecycle::Count::FrameScriptPromotions,
                    1,
                );
            }
            Self::Two(pair) => {
                let replace = pair
                    .iter()
                    .position(|(number, _)| *number == frame)
                    .or_else(|| pair.iter().position(|(_, callback)| callback.is_none()));
                if let Some(index) = replace {
                    pair[index] = (frame, Some(callback));
                    return;
                }
                let mut entries = Vec::with_capacity(3);
                entries.extend(pair.iter().filter_map(|&(number, cb)| Some((number, cb?))));
                entries.push((frame, callback));
                *self = Self::from_entries(entries);
            }
            Self::Sparse(table) => {
                table.entries.insert(frame, callback);
                let used = table.entries.len();
                if used >= table.next_density_check {
                    table.next_density_check = used * 2;
                    if table
                        .entries
                        .keys()
                        .all(|&k| usize::from(k) < used * DENSE_SPAN_PER_CALLBACK)
                    {
                        *self = Self::from_entries(table.entries.drain().collect());
                    }
                }
            }
            Self::Indexed(table) => {
                let index = usize::from(frame);
                if index >= table.slots.len() {
                    if index + 1 > (table.used + 1) * SPARSE_SPAN_PER_CALLBACK {
                        let mut entries = table.entries();
                        entries.push((frame, callback));
                        *self = Self::from_entries(entries);
                        return;
                    }
                    table.slots.resize(index + 1, None);
                }
                if table.slots[index].replace(callback).is_none() {
                    table.used += 1;
                }
            }
        }
    }

    pub(super) fn remove(&mut self, frame: FrameNumber) {
        match self {
            Self::One(only, _) if *only == frame => *self = Self::Empty,
            Self::Two(pair) => {
                if let Some((_, slot)) = pair.iter_mut().find(|(number, _)| *number == frame) {
                    *slot = None;
                    // Keep the two entries available for repeated remove/install calls.
                    if pair.iter().all(|(_, callback)| callback.is_none()) {
                        *self = Self::Empty;
                    }
                }
            }
            Self::Sparse(table) => {
                if table.entries.remove(&frame).is_none() {
                    return;
                }
                let used = table.entries.len();
                if used == 0 {
                    *self = Self::Empty;
                } else if table.entries.allocation_size()
                    > (used * SPARSE_SPAN_PER_CALLBACK).max(8) * size_of::<Entry<'gc>>()
                {
                    // Removed buckets can lower reported capacity while their pages
                    // are still allocated. Reclaim based on the backing allocation.
                    table.entries.shrink_to(used + used / 2);
                    table.next_density_check = (used * 2).max(8);
                }
            }
            Self::Indexed(table) => {
                if table
                    .slots
                    .get_mut(usize::from(frame))
                    .and_then(Option::take)
                    .is_some()
                {
                    table.used -= 1;
                    if table.used == 0 {
                        *self = Self::Empty;
                    } else if table.slots.capacity()
                        > (table.used * SPARSE_SPAN_PER_CALLBACK).max(8)
                    {
                        *self = Self::from_entries(table.entries());
                    }
                }
            }
            _ => {}
        }
    }

    #[cfg(any(test, feature = "lifecycle_counts"))]
    pub(super) fn trace_slots(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::One(..) => 1,
            Self::Two(_) => 2,
            Self::Sparse(table) => table.entries.len(),
            Self::Indexed(table) => table.slots.len(),
        }
    }

    #[cfg(any(test, feature = "lifecycle_counts"))]
    pub(super) fn backing_bytes(&self) -> usize {
        match self {
            Self::Two(_) => size_of::<Pair<'gc>>(),
            Self::Sparse(table) => size_of::<Sparse<'gc>>() + table.entries.allocation_size(),
            Self::Indexed(table) => {
                size_of::<Indexed<'gc>>() + table.slots.capacity() * size_of::<Slot<'gc>>()
            }
            _ => 0,
        }
    }
}

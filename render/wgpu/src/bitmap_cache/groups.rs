//! A freshly constructed panel can issue the same filtered draws into new
//! cacheAsBitmap handles. Retain only versioned native outputs, never a movie
//! or display object. The new handle always gets its own writable pixels.
use super::{CacheImage, History};
use crate::{
    gpu_resources::{CommandEncoder, Texture},
    render_snapshot::SnapshotCommand,
    resource_scheduler::{CacheTicket, Reclaim, ReclaimClass, ResourceScheduler},
};
use lru::LruCache;
use parking_lot::Mutex;
use std::{
    hash::{Hash, Hasher},
    num::NonZeroUsize,
    sync::{Arc, atomic::AtomicBool},
};

const LIMIT: u64 = 24 << 20;
const MAX_ENTRIES: usize = 768;
const MAX_AGE: u64 = 3600;

impl History {
    /// A hash is just a lookup hint. Replay always compares every node, input
    /// version, shape dependency, filter and render setting.
    pub(crate) fn group_key(&self, width: u32, height: u32, samples: u32) -> Option<u64> {
        if self.filters.is_empty()
            || self.nodes.is_empty()
            || self.nodes.len() > 64
            || u64::from(width) * u64::from(height) > 65536
        {
            return None;
        }
        let mut hash = fnv::FnvHasher::default();
        (
            width,
            height,
            samples,
            self.quality as u8,
            self.clear.to_rgba(),
        )
            .hash(&mut hash);
        self.filters.hash(&mut hash);
        for node in &self.nodes {
            let matrix = match &node.command {
                SnapshotCommand::Bitmap {
                    resource,
                    transform,
                    ..
                }
                | SnapshotCommand::Shape {
                    resource,
                    transform,
                } => {
                    resource.hash(&mut hash);
                    if transform.perspective_projection.is_some() || transform.tz != 0.0 {
                        return None;
                    }
                    &transform.matrix
                }
                SnapshotCommand::BitmapRect { color, matrix }
                | SnapshotCommand::Rect { color, matrix }
                | SnapshotCommand::Line { color, matrix, .. } => {
                    color.to_rgba().hash(&mut hash);
                    matrix
                }
                _ => return None,
            };
            (
                matrix.tx.get(),
                matrix.ty.get(),
                matrix.a.to_bits(),
                matrix.d.to_bits(),
            )
                .hash(&mut hash);
        }
        Some(hash.finish())
    }
}

struct Entry {
    source: Arc<CacheImage>,
    version: u64,
    samples: u32,
    submitted: Arc<AtomicBool>,
    used: u64,
    frame: u64,
    ticket: CacheTicket,
}
struct State {
    entries: LruCache<u64, Entry>,
    bytes: u64,
    frame: u64,
}
impl State {
    fn pop(&mut self) -> Option<Entry> {
        let (_, entry) = self.entries.pop_lru()?;
        self.bytes -= entry.ticket.bytes();
        Some(entry)
    }
}
pub(crate) struct Groups {
    state: Mutex<State>,
    scheduler: ResourceScheduler,
}
impl Reclaim for Groups {
    fn oldest(&self) -> Option<u64> {
        self.state.lock().entries.peek_lru().map(|(_, v)| v.used)
    }
    fn evict_oldest(&self) -> bool {
        let removed = self.state.lock().pop();
        removed.is_some()
    }
}
impl Groups {
    pub(crate) fn new(scheduler: &ResourceScheduler) -> Arc<Self> {
        let groups = Arc::new(Self {
            state: Mutex::new(State {
                entries: LruCache::new(NonZeroUsize::new(MAX_ENTRIES).unwrap()),
                bytes: 0,
                frame: 0,
            }),
            scheduler: scheduler.clone(),
        });
        scheduler.register(ReclaimClass::Cache, groups.clone());
        groups
    }
    pub(crate) fn begin_frame(&self) {
        let mut state = self.state.lock();
        state.frame += 1;
        for _ in 0..8 {
            if state
                .entries
                .peek_lru()
                .is_none_or(|(_, v)| state.frame - v.frame < MAX_AGE)
            {
                break;
            }
            state.pop();
        }
    }
    pub(crate) fn lookup(
        &self,
        key: u64,
        next: &History,
        destination: &CacheImage,
        samples: u32,
        encoder: &CommandEncoder,
    ) -> Option<Texture> {
        let mut state = self.state.lock();
        let frame = state.frame;
        let entry = state.entries.get_mut(&key)?;
        let image = &entry.source;
        if image.owner == destination.owner
            || entry.version != image.version()
            || image.width != destination.width
            || image.height != destination.height
            || entry.samples != samples
            || image.device_generation != destination.device_generation
            || !encoder.can_read_bitmap_write(&entry.submitted)
        {
            return None;
        }
        let previous = image
            .history
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let old = previous.as_ref()?;
        if old.clear != next.clear
            || old.quality != next.quality
            || old.filters != next.filters
            || old.nodes != next.nodes
            || old.dependencies != next.dependencies
        {
            return None;
        }
        entry.frame = frame;
        entry.used = self.scheduler.tick();
        Some(image.resident.get()?.texture.clone())
    }
    pub(crate) fn store(
        &self,
        key: u64,
        image: &CacheImage,
        samples: u32,
        submitted: Arc<AtomicBool>,
    ) {
        let bytes =
            u64::from(image.width) * u64::from(image.height) * 4 + size_of::<Entry>() as u64 + 512;
        let Some(source) = image.weak_self.upgrade() else {
            return;
        };
        let mut state = self.state.lock();
        if let Some(old) = state.entries.pop(&key) {
            state.bytes -= old.ticket.bytes();
        }
        if state.bytes + bytes > LIMIT || state.entries.len() == MAX_ENTRIES {
            state.pop();
        }
        if state.bytes + bytes > LIMIT {
            return;
        }
        let Some(ticket) = self.scheduler.admit_optional(ReclaimClass::Cache, bytes) else {
            return;
        };
        let frame = state.frame;
        state.bytes += bytes;
        state.entries.put(
            key,
            Entry {
                source,
                version: image.version(),
                samples,
                submitted,
                used: self.scheduler.tick(),
                frame,
                ticket,
            },
        );
    }
}

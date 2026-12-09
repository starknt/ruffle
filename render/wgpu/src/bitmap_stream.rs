//! Short, learned runs of immutable JPEG frames. No texture, movie or VM
//! reference crosses into the worker. A prediction can only avoid a decode.
use lru::LruCache;
use ruffle_memory::{MemoryKind, MemoryLease, MemoryScope, PressureLevel, SymbolId};
use ruffle_render::bitmap::{Bitmap, BitmapFormat, BitmapSize, FrameSource};
use ruffle_render::error::Error;
use std::num::NonZeroUsize;
use std::sync::{Arc, OnceLock, Weak};

const LOOKAHEAD: usize = 3;
const JOBS: usize = 8;
const MAX_BYTES: u64 = 32 << 20;
const EXPIRE: u64 = 9;

struct Frame {
    source: FrameSource,
    size: BitmapSize,
    next: Option<SymbolId>,
    confidence: u8,
}
impl Frame {
    fn observe(&mut self, id: SymbolId) {
        // Consecutive symbols are common on exported animation timelines.
        // Never invent an ID. A gap in a repeated run (e.g. a GPU cache hit)
        // should not displace its observed successor on the very next loop.
        let adjacent = |n: SymbolId| n.character_id.abs_diff(self.source.id.character_id) == 1;
        if self.next == Some(id) {
            self.confidence = (self.confidence + 1).min(4);
        } else if self.confidence > 1 && (!adjacent(id) || self.next.is_some_and(adjacent)) {
            self.confidence -= 1;
        } else {
            self.next = Some(id);
            self.confidence = if adjacent(id) { 2 } else { 1 };
        }
    }
}

struct Ready {
    bitmap: Bitmap<'static>,
    _pixels: MemoryLease,
    _slot: Arc<()>,
}
struct Ticket {
    id: SymbolId,
    expires: u64,
    result: Arc<OnceLock<Ready>>,
}

pub(crate) struct Stream {
    enabled: bool,
    tick: u64,
    frames: LruCache<SymbolId, Frame>,
    last: LruCache<u64, (SymbolId, u64)>,
    tickets: Vec<Ticket>,
    // A canceled job keeps its slot until its worker exits.
    slots: Arc<()>,
}

impl Default for Stream {
    fn default() -> Self {
        Self {
            enabled: !cfg!(target_os = "android")
                && std::env::var_os("RUFFLE_BITMAP_STREAM").is_none_or(|s| s != "0"),
            tick: 0,
            frames: LruCache::new(NonZeroUsize::new(192).unwrap()),
            last: LruCache::new(NonZeroUsize::new(8).unwrap()),
            tickets: Vec::new(),
            slots: Arc::new(()),
        }
    }
}
impl Stream {
    fn bytes(size: BitmapSize) -> u64 {
        (u64::from(size.width) * u64::from(size.height)).saturating_mul(4)
    }

    pub fn accepts(&self, size: BitmapSize) -> bool {
        self.enabled && (4 << 20 < Self::bytes(size)) && Self::bytes(size) <= MAX_BYTES
    }

    pub fn clear(&mut self) {
        self.tickets.clear();
        self.last.clear();
        self.frames.clear();
    }

    pub fn begin_frame(&mut self) {
        self.tick = self.tick.wrapping_add(1);
        if !self.tickets.is_empty() {
            if MemoryScope::current().manager().pressure().level >= PressureLevel::High {
                self.clear();
            } else {
                self.tickets.retain(|ticket| ticket.expires > self.tick);
            }
        }
    }

    pub fn decode(
        &mut self,
        source: FrameSource,
        size: BitmapSize,
        fallback: impl FnOnce() -> Result<Bitmap<'static>, Error>,
    ) -> Result<Bitmap<'static>, Error> {
        let id = source.id;
        let known = self.frames.get(&id).is_some_and(|f| {
            f.size.width == size.width
                && f.size.height == size.height
                && Weak::ptr_eq(&source.decoder, &f.source.decoder)
        });
        let mut predicted = false;
        let prepared = self
            .tickets
            .iter()
            .position(|t| t.id == id)
            .and_then(|index| {
                let ticket = self.tickets.swap_remove(index);
                if !known {
                    return None;
                }
                // Either the worker has published and dropped its temporary Arc,
                // or we immediately take the ordinary synchronous path.
                predicted = true;
                Arc::into_inner(ticket.result)?.into_inner()
            });
        ruffle_render::profile::work(|w| {
            w.bitmap_stream_requests += 1;
            w.bitmap_stream_hits += u64::from(prepared.is_some());
            w.bitmap_stream_late += u64::from(predicted && prepared.is_none());
        });
        let bitmap = match prepared {
            Some(ready) => ready.bitmap,
            None => fallback()?,
        };
        if bitmap.format() != BitmapFormat::Rgba
            || bitmap.width() != size.width
            || bitmap.height() != size.height
            || !self.accepts(size)
        {
            return Ok(bitmap);
        }
        if !known {
            self.frames.put(
                id,
                Frame {
                    source,
                    size,
                    next: None,
                    confidence: 0,
                },
            );
        }
        if let Some((previous, tick)) = self.last.put(id.movie_id, (id, self.tick))
            && self.tick.wrapping_sub(tick) <= EXPIRE
            && previous != id
            && let Some(old) = self.frames.get_mut(&previous)
        {
            old.observe(id);
        }
        let mut cursor = id;
        // Interleaved timelines need fewer lead frames per movie.
        let active = self
            .last
            .iter()
            .filter(|(_, (_, t))| self.tick.wrapping_sub(*t) <= EXPIRE)
            .count();
        let mut predicted = smallvec::SmallVec::<[SymbolId; LOOKAHEAD]>::new();
        for _ in 0..LOOKAHEAD.min(JOBS / active.max(1)) {
            let Some(next) = self.frames.peek(&cursor).and_then(|f| f.next) else {
                break;
            };
            if next == id {
                break;
            }
            predicted.push(next);
            cursor = next;
        }
        // Invalidate abandoned branches before admitting new work. Workers
        // check a weak ticket so a canceled, queued decode does no work.
        self.tickets
            .retain(|t| t.id.movie_id != id.movie_id || predicted.contains(&t.id));
        for next in predicted {
            if !self.tickets.iter().any(|t| t.id == next) && !self.schedule(next) {
                break;
            }
        }
        Ok(bitmap)
    }

    fn schedule(&mut self, id: SymbolId) -> bool {
        if Arc::strong_count(&self.slots) > JOBS || self.tickets.len() >= JOBS {
            return false;
        }
        let Some(frame) = self.frames.peek(&id) else {
            return false;
        };
        let scope = MemoryScope::current();
        if scope.manager().pressure().level >= PressureLevel::High {
            return false;
        }
        let size = frame.size;
        let bytes = Self::bytes(size);
        // Allow for decoder scratch, expanded RGB, alpha and the final RGBA.
        let Some(lease) = scope.try_reserve(MemoryKind::Decode, bytes * 3) else {
            return false;
        };
        let decoder = frame.source.decoder.clone();
        let slot = Arc::clone(&self.slots);
        let result = Arc::new(OnceLock::new());
        let destination = Arc::downgrade(&result);
        self.tickets.push(Ticket {
            id,
            expires: self.tick.saturating_add(EXPIRE),
            result,
        });
        rayon::spawn_fifo(move || {
            if destination.strong_count() == 0 {
                return;
            }
            if let Some(source) = decoder.upgrade()
                && let Ok(bitmap) = scope.enter(|| source.decode_frame())
                && bitmap.format() == BitmapFormat::Rgba
                && bitmap.width() == size.width
                && bitmap.height() == size.height
                && bitmap.data().len() as u64 == bytes
                && let Some(cell) = destination.upgrade()
            {
                let _ = cell.set(Ready {
                    bitmap,
                    _pixels: lease.commit(bytes),
                    _slot: slot,
                });
            }
        });
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ruffle_memory::{MemoryManager, SymbolId};
    use ruffle_render::bitmap::{BitmapFormat, FrameDecoder};
    use std::sync::Arc;
    const SIZE: BitmapSize = BitmapSize {
        width: 1536,
        height: 1024,
    };

    struct Decoder(u8);
    impl FrameDecoder for Decoder {
        fn decode_frame(&self) -> Result<Bitmap<'static>, Error> {
            Ok(Bitmap::new(
                SIZE.width,
                SIZE.height,
                BitmapFormat::Rgba,
                vec![self.0; (SIZE.width * SIZE.height * 4) as usize],
            ))
        }
    }
    fn next(stream: &mut Stream, sources: &[Arc<Decoder>], id: u16, calls: &mut u32) {
        let decoder = &sources[usize::from(id)];
        let frame = FrameSource {
            id: SymbolId {
                movie_id: 1,
                character_id: id,
            },
            decoder: Arc::<Decoder>::downgrade(decoder),
        };
        let bitmap = stream
            .decode(frame, SIZE, || {
                *calls += 1;
                decoder.decode_frame()
            })
            .unwrap();
        assert_eq!(bitmap.data()[0], decoder.0);
    }

    #[test]
    fn warms_an_observed_loop_rechecks_the_source_and_releases_idle_frames() {
        let manager = MemoryManager::new(512 << 20);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let mut sources: Vec<_> = (0..5).map(|i| Arc::new(Decoder(i))).collect();
        let mut stream = Stream::default();
        let mut calls = 0;
        let scope = manager.player();
        let step = |stream: &mut Stream, sources: &[_], id, calls: &mut u32| {
            pool.install(|| {
                scope.enter(|| {
                    stream.begin_frame();
                    next(stream, sources, id, calls);
                })
            });
            // FIFO barrier on this test's only worker. The renderer never waits.
            let (tx, rx) = std::sync::mpsc::channel();
            pool.spawn_fifo(move || tx.send(()).unwrap());
            rx.recv().unwrap();
        };
        for id in [4, 3, 2, 1, 0, 4] {
            step(&mut stream, &sources, id, &mut calls);
        }
        let before = calls;
        step(&mut stream, &sources, 3, &mut calls);
        assert_eq!(
            calls, before,
            "an already prepared frame was synchronously decoded"
        );
        sources[2] = Arc::new(Decoder(99));
        step(&mut stream, &sources, 2, &mut calls);
        assert_eq!(calls, before + 1);
        for _ in 0..32 {
            stream.begin_frame();
        }
        assert_eq!(manager.snapshot().active_bytes, 0);
        assert_eq!(manager.snapshot().reserved_bytes, 0);
        assert!(sources.iter().all(|s| Arc::strong_count(s) == 1));
    }

    #[test]
    fn one_skipped_frame_does_not_overwrite_a_learned_run() {
        let manager = MemoryManager::new(1 << 20); // history, but no worker allocations
        let mut stream = Stream::default();
        let sources: Vec<_> = (0..4).map(|i| Arc::new(Decoder(i))).collect();
        let mut calls = 0;
        manager.player().enter(|| {
            for id in [3, 2, 1, 0, 3, 2, 1, 0, 3, 1] {
                stream.begin_frame();
                next(&mut stream, &sources, id, &mut calls);
            }
        });
        let symbol = SymbolId {
            movie_id: 1,
            character_id: 3,
        };
        assert_eq!(
            stream
                .frames
                .peek(&symbol)
                .unwrap()
                .next
                .unwrap()
                .character_id,
            2
        );
    }

    #[test]
    fn no_speculation_over_budget_or_on_small_images() {
        let manager = MemoryManager::new(1 << 20);
        let mut stream = Stream::default();
        assert!(!stream.accepts(BitmapSize {
            width: 128,
            height: 256
        }));
        assert!(!stream.accepts(BitmapSize {
            width: u32::MAX,
            height: u32::MAX
        }));
        let sources: Vec<_> = (0..5).map(|i| Arc::new(Decoder(i))).collect();
        let mut calls = 0;
        manager.player().enter(|| {
            for id in (0..5).cycle().take(12) {
                stream.begin_frame();
                next(&mut stream, &sources, id, &mut calls);
            }
        });
        assert_eq!(calls, 12);
        assert_eq!(manager.snapshot().reserved_bytes, 0);
    }
}

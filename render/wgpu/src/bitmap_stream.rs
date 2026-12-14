//! Short, learned runs of immutable JPEG frames. No texture, movie or VM
//! reference crosses into the worker. A prediction can only avoid a decode.
use lru::LruCache;
use ruffle_memory::{MemoryKind, MemoryLease, MemoryScope, PressureLevel, SymbolId};
use ruffle_render::bitmap::{Bitmap, BitmapFormat, BitmapSize, FrameSource};
use ruffle_render::error::Error;
use std::num::NonZeroUsize;
use std::sync::{Arc, OnceLock, Weak};

const LOOKAHEAD: usize = 3;
const JOBS: usize = 12;
const MAX_BYTES: u64 = 32 << 20;
const EXPIRE: u64 = 16;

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
        self.enabled && (2 << 20..=MAX_BYTES).contains(&Self::bytes(size))
    }

    fn valid(bitmap: &Bitmap<'_>, size: BitmapSize) -> bool {
        matches!(bitmap.format(), BitmapFormat::Rgb | BitmapFormat::Rgba)
            && bitmap.width() == size.width
            && bitmap.height() == size.height
            && bitmap.data().len()
                == bitmap
                    .format()
                    .length_for_size(size.width as usize, size.height as usize)
    }

    pub fn define(&mut self, source: FrameSource, size: BitmapSize) {
        if !self.accepts(size) {
            return;
        }
        let id = source.id;
        // A stale worker must never publish pixels for a redefined symbol.
        self.tickets.retain(|ticket| ticket.id != id);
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

    // The sequence may be entered at either end, or in the middle after
    // some images were already resident on the GPU. Only use live definitions
    // of the same size from this movie. Nothing is queued at definition time.
    fn seed_run(&mut self, prev: Option<SymbolId>, id: SymbolId, size: BitmapSize) {
        // A run inferred from just one endpoint is provisional. Playback
        // may start on its last frame and immediately wrap the other way.
        if self
            .frames
            .peek(&id)
            .is_none_or(|f| f.next.is_some() && (f.confidence != 0 || prev.is_none()))
        {
            return;
        }
        let matches = |character_id| {
            self.frames
                .peek(&SymbolId { character_id, ..id })
                .is_some_and(|f| {
                    f.size.width == size.width
                        && f.size.height == size.height
                        && f.source.decoder.strong_count() > 0
                })
        };
        let mut lo = id.character_id;
        let mut hi = lo;
        while lo > 0 && matches(lo - 1) {
            lo -= 1;
        }
        while hi < u16::MAX && matches(hi + 1) {
            hi += 1;
        }
        if hi - lo < 3 {
            return;
        }
        let descending = match prev {
            Some(p) if p.movie_id == id.movie_id && (lo..=hi).contains(&p.character_id) => {
                // GPU hits can hide a step. Accept a single skip, including
                // across the loop boundary, only if the direction is unambiguous.
                let count = u32::from(hi - lo) + 1;
                let forward =
                    (u32::from(id.character_id) + count - u32::from(p.character_id)) % count;
                let backward = count - forward;
                if forward == 0 || forward == backward || forward.min(backward) > 2 {
                    return;
                }
                backward < forward
            }
            // A single still image must not warm its neighbours. With at
            // least eight matching frames and an endpoint, try the interior.
            None if hi - lo >= 7 && (id.character_id == lo || id.character_id == hi) => {
                id.character_id == hi
            }
            _ => return,
        };
        for n in lo..=hi {
            let character_id = if descending {
                if n == lo { hi } else { n - 1 }
            } else if n == hi {
                lo
            } else {
                n + 1
            };
            let frame = self
                .frames
                .peek_mut(&SymbolId {
                    character_id: n,
                    ..id
                })
                .unwrap();
            // One earlier non-adjacent observation can be a skipped frame.
            // Preserve successors confirmed by repeated observations.
            if frame.confidence < 2 {
                frame.next = Some(SymbolId { character_id, ..id });
                // Only a second observation can confirm the direction.
                frame.confidence = if prev.is_some() { 2 } else { 0 };
            }
        }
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
        if !known {
            let bitmap = fallback()?;
            if self.accepts(size) && Self::valid(&bitmap, size) {
                self.define(source, size);
                self.predict(id, size);
            }
            return Ok(bitmap);
        }

        // Return the consumed slot to the budget before admitting a successor.
        // On a cold miss, overlap the next decode with the current one.
        let bitmap = prepared.map(|ready| ready.bitmap);
        self.predict(id, size);
        if let Some(bitmap) = bitmap {
            return Ok(bitmap);
        }
        let result = fallback();
        if !result
            .as_ref()
            .is_ok_and(|bitmap| Self::valid(bitmap, size))
        {
            self.frames.pop(&id);
            self.last.pop(&id.movie_id);
            self.tickets.retain(|t| t.id.movie_id != id.movie_id);
        }
        result
    }

    fn predict(&mut self, id: SymbolId, size: BitmapSize) {
        let prev = self
            .last
            .put(id.movie_id, (id, self.tick))
            .filter(|&(_, tick)| self.tick.wrapping_sub(tick) <= EXPIRE)
            .map(|(previous, _)| previous);
        self.seed_run(prev, id, size);
        if let Some(previous) = prev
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
                && Self::valid(&bitmap, size)
                && let Some(cell) = destination.upgrade()
            {
                let _ = cell.set(Ready {
                    _pixels: lease.commit(bitmap.data().len() as u64),
                    bitmap,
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
    fn first_pass_prefetches_defined_neighbors_without_decoding_unseen_movies() {
        let manager = MemoryManager::new(512 << 20);
        let sources: Vec<_> = (0..7).map(|i| Arc::new(Decoder(i))).collect();
        let mut stream = Stream::default();
        let mut calls = 0;
        manager.player().enter(|| {
            for id in 1..=6 {
                let id = SymbolId {
                    movie_id: 1,
                    character_id: id,
                };
                stream.define(
                    FrameSource {
                        id,
                        decoder: Arc::<Decoder>::downgrade(&sources[usize::from(id.character_id)]),
                    },
                    SIZE,
                );
            }
            assert!(stream.tickets.is_empty());
            stream.begin_frame();
            next(&mut stream, &sources, 6, &mut calls);
            stream.begin_frame();
            next(&mut stream, &sources, 5, &mut calls);
            assert!(stream.tickets.iter().any(|t| t.id.character_id == 4));
            assert!(stream.tickets.iter().any(|t| t.id.character_id == 3));
            assert!(stream.tickets.iter().all(|t| t.id.movie_id == 1));
        });
    }

    fn announce(
        stream: &mut Stream,
        movie_id: u64,
        character_id: u16,
        src: &Arc<Decoder>,
        size: BitmapSize,
    ) {
        stream.define(
            FrameSource {
                id: SymbolId {
                    movie_id,
                    character_id,
                },
                decoder: Arc::<Decoder>::downgrade(src),
            },
            size,
        );
    }

    #[test]
    fn definitions_are_weak_and_do_not_bridge_gaps_or_other_movies() {
        let source = Arc::new(Decoder(1));
        let mut stream = Stream::default();
        let key = |character_id| SymbolId {
            movie_id: 1,
            character_id,
        };
        for n in [1, 2, 4, 5] {
            announce(&mut stream, 1, n, &source, SIZE);
        }
        announce(&mut stream, 2, 3, &source, SIZE);
        stream.seed_run(Some(key(1)), key(2), SIZE);
        assert!(stream.frames.peek(&key(2)).unwrap().next.is_none());
        announce(
            &mut stream,
            1,
            3,
            &source,
            BitmapSize {
                width: SIZE.width + 1,
                ..SIZE
            },
        );
        stream.seed_run(Some(key(1)), key(2), SIZE);
        assert!(stream.frames.peek(&key(2)).unwrap().next.is_none());
        announce(&mut stream, 1, 3, &Arc::new(Decoder(3)), SIZE);
        stream.seed_run(Some(key(1)), key(2), SIZE);
        assert!(stream.frames.peek(&key(2)).unwrap().next.is_none());
        announce(&mut stream, 1, 3, &source, SIZE);
        stream.seed_run(Some(key(1)), key(2), SIZE);
        assert_eq!(stream.frames.peek(&key(2)).unwrap().next, Some(key(3)));
        assert_eq!(stream.frames.peek(&key(5)).unwrap().next, Some(key(1)));
        assert_eq!(Arc::strong_count(&source), 1);
        assert!(stream.tickets.is_empty());
    }

    #[test]
    fn replacing_a_definition_discards_its_prepared_pixels() {
        let source = Arc::new(Decoder(1));
        let replacement = Arc::new(Decoder(77));
        let mut stream = Stream::default();
        let manager = MemoryManager::new(256 << 20);
        let id = SymbolId {
            movie_id: 1,
            character_id: 0,
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let scope = manager.player();
        announce(&mut stream, 1, 0, &source, SIZE);
        pool.install(|| scope.enter(|| assert!(stream.schedule(id))));
        let (tx, rx) = std::sync::mpsc::channel();
        pool.spawn_fifo(move || tx.send(()).unwrap());
        rx.recv().unwrap();
        assert!(stream.tickets[0].result.get().is_some());
        scope.enter(|| {
            announce(&mut stream, 1, 0, &replacement, SIZE);
            assert!(stream.tickets.is_empty());
            assert_eq!(manager.snapshot().active_bytes, 0);
            let mut calls = 0;
            next(&mut stream, &[replacement], 0, &mut calls);
            assert_eq!(calls, 1);
        });
    }

    #[test]
    fn an_early_skip_or_wrap_does_not_become_a_permanent_hole() {
        let owner = Arc::new(Decoder(3));
        let key = |character_id| SymbolId {
            movie_id: 1,
            character_id,
        };
        for (first, second, next) in [(8, 6, 5), (1, 8, 7), (7, 1, 2), (3, 5, 6)] {
            let mut stream = Stream::default();
            for n in 1..=8 {
                announce(&mut stream, 1, n, &owner, SIZE);
            }
            stream.seed_run(Some(key(first)), key(second), SIZE);
            assert_eq!(
                stream.frames.peek(&key(second)).unwrap().next,
                Some(key(next))
            );
        }
    }

    #[test]
    fn a_real_wrap_corrects_the_entire_tentative_run_on_the_second_frame() {
        let manager = MemoryManager::new(1 << 20); // Observe order without admitting work.
        let sources: Vec<_> = (0..=13).map(|i| Arc::new(Decoder(i))).collect();
        let key = |character_id| SymbolId {
            movie_id: 1,
            character_id,
        };
        manager.player().enter(|| {
            for (first, second, descending) in
                [(1, 13, true), (1, 12, true), (13, 1, false), (13, 2, false)]
            {
                let mut stream = Stream::default();
                for id in 1..=13 {
                    announce(&mut stream, 1, id, &sources[usize::from(id)], SIZE);
                }
                for id in [first, second] {
                    stream.begin_frame();
                    next(&mut stream, &sources, id, &mut 0);
                }
                for id in 1..=13 {
                    let expected = if descending {
                        (id + 11) % 13 + 1
                    } else {
                        id % 13 + 1
                    };
                    assert_eq!(
                        stream.frames.peek(&key(id)).unwrap().next,
                        Some(key(expected)),
                        "wrong successor for {id} after {first} -> {second}"
                    );
                }
            }
        });
    }

    #[test]
    fn an_unconfirmed_jump_is_repaired_by_a_dense_sequence() {
        let owner = Arc::new(Decoder(3));
        let key = |character_id| SymbolId {
            movie_id: 1,
            character_id,
        };
        let mut stream = Stream::default();
        for n in 1..=8 {
            announce(&mut stream, 1, n, &owner, SIZE);
        }
        stream.frames.peek_mut(&key(8)).unwrap().observe(key(6));
        stream.seed_run(Some(key(6)), key(5), SIZE);
        assert_eq!(stream.frames.peek(&key(8)).unwrap().next, Some(key(7)));
    }

    #[test]
    fn known_followers_start_before_the_current_synchronous_decode() {
        let manager = MemoryManager::new(512 << 20);
        let sources: Vec<_> = (0..7).map(|i| Arc::new(Decoder(i))).collect();
        let mut stream = Stream::default();
        manager.player().enter(|| {
            for id in 1..=6 {
                announce(&mut stream, 1, id, &sources[usize::from(id)], SIZE);
            }
            next(&mut stream, &sources, 6, &mut 0);
            let src = FrameSource {
                id: SymbolId {
                    movie_id: 1,
                    character_id: 5,
                },
                decoder: Arc::<Decoder>::downgrade(&sources[5]),
            };
            let result = stream.decode(src, SIZE, || {
                let ledger = manager.snapshot();
                assert!(
                    ledger.active_bytes + ledger.reserved_bytes > 0,
                    "no work in flight"
                );
                sources[5].decode_frame()
            });
            assert_eq!(result.unwrap().data()[0], 5);
        });
    }

    #[test]
    fn only_a_long_run_entered_at_its_edge_can_start_with_one_observation() {
        let manager = MemoryManager::new(512 << 20);
        let sources: Vec<_> = (0..9).map(|i| Arc::new(Decoder(i))).collect();
        manager.player().enter(|| {
            for (length, first, expected) in
                [(5, 5, None), (8, 4, None), (8, 8, Some(7)), (8, 1, Some(2))]
            {
                let mut stream = Stream::default();
                for id in 1..=length {
                    announce(&mut stream, 1, id, &sources[usize::from(id)], SIZE);
                }
                assert!(stream.tickets.is_empty());
                next(&mut stream, &sources, first, &mut 0);
                assert_eq!(stream.tickets.first().map(|t| t.id.character_id), expected);
            }
        });
    }

    #[test]
    fn stage_sized_rgb_runs_prefetch_without_changing_the_format() {
        const STAGE: BitmapSize = BitmapSize {
            width: 960,
            height: 560,
        };
        struct OpaqueFrame(u8);
        impl FrameDecoder for OpaqueFrame {
            fn decode_frame(&self) -> Result<Bitmap<'static>, Error> {
                Ok(Bitmap::new(
                    STAGE.width,
                    STAGE.height,
                    BitmapFormat::Rgb,
                    vec![self.0; (STAGE.width * STAGE.height * 3) as usize],
                ))
            }
        }
        let manager = MemoryManager::new(128 << 20);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let mut stream = Stream::default();
        let sources: Vec<_> = (0..8).map(|value| Arc::new(OpaqueFrame(value))).collect();
        let source = |character_id| FrameSource {
            id: SymbolId {
                movie_id: 1,
                character_id,
            },
            decoder: Arc::<OpaqueFrame>::downgrade(&sources[usize::from(character_id)]),
        };
        for character_id in 0..8 {
            stream.define(source(character_id), STAGE);
        }
        assert!(stream.tickets.is_empty());
        pool.install(|| {
            manager.player().enter(|| {
                stream
                    .decode(source(0), STAGE, || sources[0].decode_frame())
                    .unwrap();
            });
        });
        let (sender, receiver) = std::sync::mpsc::channel();
        pool.spawn_fifo(move || sender.send(()).unwrap());
        receiver.recv().unwrap();
        let result = pool.install(|| {
            manager.player().enter(|| {
                stream
                    .decode(source(1), STAGE, || panic!("missing predicted frame"))
                    .unwrap()
            })
        });
        assert_eq!(result.format(), BitmapFormat::Rgb);
        assert_eq!(result.data().len(), 960 * 560 * 3);
        assert!(result.data().iter().all(|&channel| channel == 1));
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

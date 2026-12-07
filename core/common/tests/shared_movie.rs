use ruffle_common::tag_utils::SwfMovieData;
use std::sync::Arc;

#[test]
fn identical_movies_share_the_immutable_file_across_independent_loads() {
    let bytes = include_bytes!("../../../tests/tests/swfs/native_perf/cache_soak/child.swf");
    let load = |url: &str| {
        SwfMovieData::from_data(bytes, url.to_owned(), None, None)
            .unwrap()
            .with_shared_bytes(true)
    };
    let a = load("file:///world/one.swf");
    let b = load("file:///world/two.swf");
    assert_ne!(a.url(), b.url());
    assert!(Arc::ptr_eq(
        &a.shared_file().unwrap(),
        &b.shared_file().unwrap()
    ));
}

#[test]
fn corrupt_disk_entry_rebuilds_and_mapped_loader_bytes_are_private() {
    use ruffle_common::tag_utils::MovieCache;
    let original = include_bytes!("../../../tests/tests/swfs/native_perf/cache_soak/child.swf");
    let data = SwfMovieData::from_data(original, "file:///seed.swf".into(), None, None)
        .unwrap()
        .with_shared_bytes(true);
    let mut source = data.shared_file().unwrap().file().to_vec();
    // Use distinct content so the parallel budget test cannot keep this
    // backing alive in the process-wide interner and bypass the disk read.
    let len = 97 * 1024_u32;
    source.resize(len as usize, 0);
    source[4..8].copy_from_slice(&len.to_le_bytes());
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("cache");
    let cache = MovieCache::open(&dir).unwrap();
    let load = || {
        cache
            .load(&source, "file:///large.swf".into(), None)
            .unwrap()
    };
    drop(load());
    let entry = dir
        .read_dir()
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .find(|p| p.extension().is_some_and(|s| s == "fws"))
        .unwrap();
    let expected = std::fs::read(&entry).unwrap();
    let mut corrupt = expected.clone();
    *corrupt.last_mut().unwrap() ^= 1;
    std::fs::write(&entry, corrupt).unwrap();
    drop(load());
    assert_eq!(std::fs::read(&entry).unwrap(), expected);
    let file = load().shared_file().unwrap();
    assert_eq!(file.file(), source);
    let mut view = file.private_pages().unwrap();
    assert_eq!(view.len(), source.len());
    view[10] ^= 1;
    assert_eq!(file.file()[10], source[10]);
    assert_eq!(std::fs::read(entry).unwrap(), expected);
}

#[test]
fn lowering_the_disk_budget_reclaims_old_movies_while_live_views_remain_readable() {
    use ruffle_common::tag_utils::MovieCache;
    let original = include_bytes!("../../../tests/tests/swfs/native_perf/cache_soak/child.swf");
    let movie = SwfMovieData::from_data(original, "file:///seed.swf".into(), None, None)
        .unwrap()
        .with_shared_bytes(true);
    let mut source = movie.shared_file().unwrap().file().to_vec();
    let len = 96 * 1024_u32;
    source.resize(len as usize, 0);
    source[4..8].copy_from_slice(&len.to_le_bytes());
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("cache");
    let cache = MovieCache::open(&dir).unwrap();
    drop(
        cache
            .load(&source, "file:///large.swf".into(), None)
            .unwrap(),
    );
    let mapped = cache
        .load(&source, "file:///large.swf".into(), None)
        .unwrap();
    assert_eq!(MovieCache::usage(&dir).unwrap().0, 1);
    drop(cache);
    let smaller = MovieCache::open_with_budget(&dir, 16 * 1024).unwrap();
    assert_eq!(MovieCache::usage(&dir).unwrap(), (0, 0));
    assert_eq!(mapped.shared_file().unwrap().file(), source);
    drop(
        smaller
            .load(&source, "file:///other.swf".into(), None)
            .unwrap(),
    );
    assert_eq!(MovieCache::usage(&dir).unwrap(), (0, 0));
}

#[test]
fn live_movie_reuse_skips_disk_and_does_not_keep_unloaded_movies_alive() {
    use ruffle_common::tag_utils::MovieCache;
    let seed = include_bytes!("../../../tests/tests/swfs/native_perf/cache_soak/child.swf");
    let mut bytes = SwfMovieData::from_data(seed, "a".into(), None, None)
        .unwrap()
        .with_shared_bytes(true)
        .shared_file()
        .unwrap()
        .file()
        .to_vec();
    bytes.resize(100_000, 0);
    bytes[4..8].copy_from_slice(&100_000u32.to_le_bytes());
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("movies");
    let cache = MovieCache::open(&dir).unwrap();
    let a = cache.load(&bytes, "https://a.test/1".into(), None).unwrap();
    let weak = Arc::downgrade(&a.shared_file().unwrap());
    MovieCache::clear(&dir).unwrap();
    let b = cache
        .clone()
        .load(&bytes, "https://a.test/2".into(), None)
        .unwrap();
    assert_eq!(
        MovieCache::usage(&dir).unwrap().0,
        0,
        "redecoded a live movie"
    );
    assert_ne!(a.url(), b.url());
    drop((a, b));
    assert!(weak.upgrade().is_none());
    drop(cache.load(&bytes, "https://a.test/3".into(), None).unwrap());
    assert_eq!(MovieCache::usage(&dir).unwrap().0, 1);
}

#[test]
fn concurrent_loads_decode_once_and_keep_separate_origins() {
    use ruffle_common::tag_utils::MovieCache;
    use std::sync::Barrier;
    let seed = include_bytes!("../../../tests/tests/swfs/native_perf/cache_soak/child.swf");
    let mut source = SwfMovieData::from_data(seed, "seed".into(), None, None)
        .unwrap()
        .with_shared_bytes(true)
        .shared_file()
        .unwrap()
        .file()
        .to_vec();
    source.resize(90_000, 0);
    source[4..8].copy_from_slice(&90_000u32.to_le_bytes());
    let tmp = tempfile::tempdir().unwrap();
    let cache = MovieCache::open(&tmp.path().join("cache")).unwrap();
    let sync = Barrier::new(6);
    std::thread::scope(|s| {
        for i in 0..6 {
            let (sync, source, cache) = (&sync, &source, &cache);
            s.spawn(move || {
                let url = format!("https://{i}.example.org/game.swf");
                sync.wait();
                let movie = cache.load(source, url.clone(), None).unwrap();
                sync.wait();
                assert_eq!(movie.url(), url);
            });
        }
    });
    let stats = cache.stats();
    assert_eq!(
        (stats.decodes, stats.memory_hits, stats.disk_hits),
        (1, 5, 0)
    );
    assert_eq!(stats.reused_bytes, 450_000);
    drop(
        cache
            .load(&source, "https://example.test".into(), None)
            .unwrap(),
    );
    assert_eq!((cache.stats().expired, cache.stats().disk_hits), (1, 1));
}

#[test]
fn large_symbol_maps_only_its_verified_file_range_and_outlives_the_movie() {
    use ruffle_common::tag_utils::MovieCache;
    let original = include_bytes!("../../../tests/tests/swfs/native_perf/cache_soak/child.swf");
    let seed = SwfMovieData::from_data(original, "file:///seed.swf".into(), None, None)
        .unwrap()
        .with_shared_bytes(true);
    let mut source = seed.shared_file().unwrap().file().to_vec();
    let length = 192 * 1024_u32;
    source.resize(length as usize, 0);
    source[4..8].copy_from_slice(&length.to_le_bytes());
    let start = 73_151;
    let end = start + 70_003;
    for (i, b) in source[start..end].iter_mut().enumerate() {
        *b = (i % 251) as u8;
    }
    let tmp = tempfile::tempdir().unwrap();
    let cache = MovieCache::open(&tmp.path().join("cache")).unwrap();
    let manager = ruffle_memory::MemoryManager::new(32 << 20);
    let mapped = || {
        manager
            .snapshot()
            .shared
            .active
            .get(&ruffle_memory::MemoryKind::MappedFile)
            .copied()
            .unwrap_or_default()
    };
    let load = || {
        manager.shared().enter(|| {
            cache
                .load(&source, "file:///mapped.swf".into(), None)
                .unwrap()
        })
    };
    let first = load();
    assert_eq!(mapped(), u64::from(length));
    // A cold load maps a private temporary file with no cache prefix.
    let bytes = first.shared_file().unwrap();
    let small = first.bitmap_payload((&bytes.file()[start..start + 65_535]).into());
    assert!(small.heap_capacity() >= 65_535);
    let exact = first.bitmap_payload((&bytes.file()[start..start + 65_536]).into());
    assert_eq!(exact.heap_capacity(), 0);
    drop(bytes);
    drop(first);
    assert_eq!(&*exact, &source[start..start + 65_536]);
    assert_eq!(mapped(), 65_536);
    drop(exact);
    assert_eq!(mapped(), 0);
    let movie = load();
    assert_eq!(cache.stats().disk_hits, 1);
    let file = movie.shared_file().unwrap();
    let weak = Arc::downgrade(&file);
    // Header bytes are not a tag, even if the remaining range would fit.
    let header = movie.bitmap_payload((&file.file()[..end]).into());
    assert!(header.heap_capacity() >= end);
    let owned = source[start..end].to_vec();
    let owned_ptr = owned.as_ptr();
    let moved = movie.bitmap_payload(owned.into());
    assert_eq!(moved.as_ptr(), owned_ptr);
    let payload = movie.bitmap_payload((&file.file()[start..end]).into());
    assert_eq!(payload.heap_capacity(), 0);
    assert_eq!(&*payload, &source[start..end]);
    let outside = movie.bitmap_payload((&source[start..end]).into());
    assert!(outside.heap_capacity() >= end - start);
    assert_eq!(&*outside, &*payload);
    assert_eq!(
        movie
            .bitmap_payload((&file.file()[start..start + 20]).into())
            .heap_capacity(),
        20
    );
    drop(file);
    drop(movie);
    assert!(weak.upgrade().is_none());
    assert_eq!(mapped(), (end - start) as u64);
    #[cfg(unix)]
    {
        // Replacing a cache path cannot retarget an existing read-only view.
        let entry = std::fs::read_dir(tmp.path().join("cache"))
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .find(|p| p.extension().is_some_and(|s| s == "fws"))
            .unwrap();
        let new = tmp.path().join("new");
        std::fs::write(&new, b"replacement").unwrap();
        std::fs::rename(&new, entry).unwrap();
    }
    drop(cache);
    drop(tmp);
    let alias = payload.clone();
    drop(payload);
    assert_eq!(&*alias, &source[start..end]);
    assert_eq!(mapped(), (end - start) as u64);
    drop(alias);
    assert_eq!(mapped(), 0);
}

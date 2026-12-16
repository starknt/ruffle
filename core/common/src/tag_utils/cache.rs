//! Verified FWS mappings. The caller grants disk eligibility only after fetching the original bytes.
use super::*;
use ruffle_memory::private_cache::{
    SharedBudget, check_ancestry, check_private_dir, check_private_file, open_private_read,
    private_dir, private_lock,
};
use std::{
    collections::{HashMap, VecDeque},
    fs,
    io::{self, Read, Write},
    path::{Path, PathBuf},
    sync::{
        Mutex, Weak,
        atomic::{AtomicU64, Ordering::Relaxed},
    },
};

const PREFIX: u64 = 72;
const MAGIC: &[u8; 8] = b"RFLSWF01";
const MAX_FILE: usize = 64 << 20;
const BUDGET: u64 = 256 << 20;

const RECENT_FILES: usize = 512;
const SESSION_BYTES: usize = 8 << 20;
const SESSION_FILES: usize = 64;

type Prepared = (HeaderExt, Weak<MovieBytes>);
type Slot = Arc<Mutex<Option<Prepared>>>;

#[derive(Default, Debug)]
struct Index {
    slots: HashMap<ContentId, Slot>,
    order: VecDeque<ContentId>,
}

#[derive(Default, Debug)]
struct Recent {
    index: Mutex<Index>,
    // Short-lived, already charged immutable bytes. Never hold a loader,
    // a script context, credentials or a movie instance here.
    session: Mutex<VecDeque<Arc<MovieBytes>>>,
    live: AtomicU64,
    mapped: AtomicU64,
    decoded: AtomicU64,
    saved_bytes: AtomicU64,
    invalidated: AtomicU64,
}

#[derive(Default, Clone, Copy, Debug)]
pub struct MovieCacheStats {
    pub memory_hits: u64,
    pub disk_hits: u64,
    pub decodes: u64,
    pub reused_bytes: u64,
    pub expired: u64,
}

impl Recent {
    fn retain_session(&self, file: &Arc<MovieBytes>) {
        let size = file.file_capacity();
        let manager = file.charge.scope().manager();
        let limit = SESSION_BYTES.min((manager.budget_bytes() / 128) as usize);
        if size > limit || manager.pressure().level != ruffle_memory::PressureLevel::Normal {
            return;
        }
        let mut entries = self.session.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(index) = entries.iter().position(|other| Arc::ptr_eq(file, other)) {
            entries.remove(index);
        }
        let mut bytes = entries.iter().map(|e| e.file_capacity()).sum::<usize>();
        while bytes + size > limit || entries.len() >= SESSION_FILES {
            bytes -= entries.pop_front().unwrap().file_capacity();
        }
        entries.push_back(file.clone());
    }

    fn slot(&self, key: ContentId) -> Slot {
        let mut index = self.index.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(slot) = index.slots.get(&key) {
            return slot.clone();
        }
        if index.slots.len() >= RECENT_FILES {
            // Skip entries still in preparation. In overload, bypass the index.
            let Some(at) = index
                .order
                .iter()
                .position(|k| Arc::strong_count(&index.slots[k]) == 1)
            else {
                return Slot::default();
            };
            let old = index.order.remove(at).unwrap();
            index.slots.remove(&old);
        }
        index.order.push_back(key);
        index.slots.entry(key).or_default().clone()
    }
}

#[derive(Clone, Debug)]
pub struct MovieCache {
    directory: PathBuf,
    budget: u64,
    host: Option<SharedBudget>,
    recent: Arc<Recent>,
}

impl MovieCache {
    pub fn managed(directory: &Path, host: SharedBudget) -> io::Result<Self> {
        Ok(Self {
            directory: private_dir(directory)?,
            budget: MAX_FILE as u64 + PREFIX,
            host: Some(host),
            recent: Arc::default(),
        })
    }

    pub fn stats(&self) -> MovieCacheStats {
        let r = &self.recent;
        MovieCacheStats {
            memory_hits: r.live.load(Relaxed),
            disk_hits: r.mapped.load(Relaxed),
            decodes: r.decoded.load(Relaxed),
            reused_bytes: r.saved_bytes.load(Relaxed),
            expired: r.invalidated.load(Relaxed),
        }
    }

    pub fn open(directory: &Path) -> io::Result<Self> {
        Self::open_with_budget(directory, BUDGET)
    }
    pub fn open_with_budget(directory: &Path, budget: u64) -> io::Result<Self> {
        let cache = Self {
            directory: private_dir(directory)?,
            budget: budget.min(BUDGET),
            host: None,
            recent: Arc::default(),
        };
        let lock = private_lock(&cache.directory.join("budget.lock"))?;
        lock.lock()?;
        cache.trim(None, 0)?;
        Ok(cache)
    }

    fn check_dir(dir: &Path) -> io::Result<()> {
        check_ancestry(dir.parent().ok_or(io::ErrorKind::InvalidInput)?)?;
        check_private_dir(dir)
    }
    fn entries(dir: &Path) -> io::Result<Vec<(std::time::SystemTime, u64, PathBuf)>> {
        let mut entries = Vec::new();
        for entry in fs::read_dir(dir)? {
            let path = entry?.path();
            if path.extension().and_then(|s| s.to_str()) != Some("fws")
                || !path
                    .file_stem()
                    .and_then(|v| v.to_str())
                    .is_some_and(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))
            {
                continue;
            }
            let meta = fs::symlink_metadata(&path)?;
            check_private_file(&path, &meta)?;
            entries.push((meta.modified()?, meta.len(), path));
        }
        Ok(entries)
    }

    pub fn usage(dir: &Path) -> io::Result<(u64, u64)> {
        Self::check_dir(dir)?;
        let lock = private_lock(&dir.join("budget.lock"))?;
        lock.lock_shared()?;
        let entries = Self::entries(dir)?;
        Ok((
            entries.len() as u64,
            entries.iter().map(|(_, bytes, _)| bytes).sum(),
        ))
    }

    pub fn clear(dir: &Path) -> io::Result<()> {
        Self::check_dir(dir)?;
        let lock = private_lock(&dir.join("budget.lock"))?;
        lock.lock()?;
        for (_, _, path) in Self::entries(dir)? {
            fs::remove_file(path)?;
        }
        Ok(())
    }

    pub fn load(
        &self,
        source: &[u8],
        url: String,
        loader_url: Option<String>,
    ) -> Result<SwfMovieData, swf::error::Error> {
        self.load_authorized(source, url, loader_url, None, true)
    }

    /// The caller already received this exact body for the current request.
    /// Session-only inputs must never read or publish a persistent FWS.
    pub fn load_session(
        &self,
        source: &[u8],
        url: String,
        loader_url: Option<String>,
    ) -> Result<SwfMovieData, swf::error::Error> {
        self.load_authorized(source, url, loader_url, None, false)
    }

    /// loadBytes already owns a complete input snapshot. Reuse only its
    /// immutable decode, rebuilding the movie and sandbox for this loader.
    pub fn load_snapshot(
        &self,
        source: &[u8],
        url: String,
        loader_url: Option<String>,
        info: LoadBytesInfo,
    ) -> Result<SwfMovieData, swf::error::Error> {
        self.load_authorized(source, url, loader_url, Some(info), false)
    }

    /// Release at most one reference per maintenance step, without waiting
    /// for a preparation worker. Active loaders continue owning their bytes.
    pub fn trim_session(&self) -> Option<usize> {
        let file = self.recent.session.try_lock().ok()?.pop_front()?;
        Some(file.file_capacity())
    }

    fn load_authorized(
        &self,
        source: &[u8],
        url: String,
        loader_url: Option<String>,
        info: Option<LoadBytesInfo>,
        persistent: bool,
    ) -> Result<SwfMovieData, swf::error::Error> {
        let length = source
            .get(4..8)
            .map(|s| u32::from_le_bytes(s.try_into().unwrap()) as usize)
            .unwrap_or(0);
        if !(64 * 1024..=MAX_FILE).contains(&length)
            || PREFIX + length as u64 > self.budget
            || source.get(3) == Some(&0)
        {
            return SwfMovieData::from_data(source, url, loader_url, info)
                .map(|m| m.with_shared_bytes(true));
        }
        // Do not promote local file inputs into an installation-wide public cache.
        if info.is_none()
            && self
                .host
                .as_ref()
                .is_some_and(|host| !host.allows_movie(&url))
        {
            return SwfMovieData::from_data(source, url, loader_url, info)
                .map(|m| m.with_shared_bytes(true));
        }
        let domain = if persistent { MAGIC } else { b"RFLMEM01" };
        let key = ContentId::from_parts(&[domain, source]);
        let slot = self.recent.slot(key);
        // Only contenders for this exact source wait, on the preparation pool.
        // The shared index is never held during disk I/O or decoding.
        let mut prepared = slot.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((header, weak)) = prepared.as_ref() {
            if let Some(file) = weak.upgrade() {
                if !persistent {
                    self.recent.retain_session(&file);
                }
                self.recent.live.fetch_add(1, Relaxed);
                self.recent.saved_bytes.fetch_add(length as u64, Relaxed);
                return Ok(SwfMovieData::from_backing(
                    header.clone(),
                    file,
                    url,
                    loader_url,
                    info,
                    source.len(),
                ));
            }
            self.recent.invalidated.fetch_add(1, Relaxed);
        }
        let path = persistent.then(|| {
            let name: String = key.0.iter().map(|b| format!("{b:02x}")).collect();
            self.directory.join(name).with_extension("fws")
        });
        if let Some(path) = &path
            && let Some((header, backing)) = self.read(path, source, length, key)
        {
            *prepared = Some((header.clone(), Arc::downgrade(&backing)));
            self.recent.mapped.fetch_add(1, Relaxed);
            if let Some(host) = &self.host {
                host.hit(path);
            }
            return Ok(SwfMovieData::from_backing(
                header,
                backing,
                url,
                loader_url,
                None,
                source.len(),
            ));
        }
        self.recent.decoded.fetch_add(1, Relaxed);
        let movie = SwfMovieData::from_data(source, url, loader_url, info)?.with_shared_bytes(true);
        if let Some(file) = movie.shared_file()
            && file.file().len() == length
        {
            *prepared = Some((movie.header().clone(), Arc::downgrade(&file)));
            if let Some(path) = path {
                let _ = self.write(&path, key, file.file());
            } else {
                self.recent.retain_session(&file);
            }
        }
        Ok(movie)
    }

    /// Move only a verified mapping paired with already validated public source
    /// bytes. A failed or refused publish leaves the legacy copy intact.
    pub fn import_verified(&self, old: &Path, url: &str, source: &[u8]) -> io::Result<bool> {
        if !self
            .host
            .as_ref()
            .is_some_and(|host| host.allows_movie(url))
            || !old.try_exists()?
            || old == self.directory
            || source.len() < 8
            || source[3] == 0
        {
            return Ok(false);
        }
        let length = u32::from_le_bytes(source[4..8].try_into().unwrap()) as usize;
        if !(64 * 1024..=MAX_FILE).contains(&length) {
            return Ok(false);
        }
        Self::check_dir(old)?;
        let key = ContentId::from_parts(&[MAGIC, source]);
        let name: String = key.0.iter().map(|b| format!("{b:02x}")).collect();
        let path = old.join(&name).with_extension("fws");
        if !path.try_exists()? {
            return Ok(false);
        }
        let lock = private_lock(&old.join("budget.lock"))?;
        lock.try_lock().map_err(io::Error::from)?;
        let (_, backing) = self
            .read(&path, source, length, key)
            .ok_or(io::ErrorKind::InvalidData)?;
        self.write(
            &self.directory.join(name).with_extension("fws"),
            key,
            backing.file(),
        )?;
        drop(backing);
        fs::remove_file(path)?;
        Ok(true)
    }

    fn read(
        &self,
        path: &Path,
        source: &[u8],
        length: usize,
        key: ContentId,
    ) -> Option<(HeaderExt, Arc<MovieBytes>)> {
        Self::check_dir(path.parent()?).ok()?;
        let mut file = open_private_read(path).ok()?;
        if file.metadata().ok()?.len() != PREFIX + length as u64 {
            return None;
        }
        let mut header = [0; PREFIX as usize];
        file.read_exact(&mut header).ok()?;
        if &header[..8] != MAGIC || header[8..40] != key.0 {
            return None;
        }
        // Writers publish by atomic replacement and never modify an existing mapping.
        let view = unsafe {
            memmap2::MmapOptions::new()
                .offset(PREFIX)
                .len(length)
                .map(&file)
                .ok()?
        };
        let checksum = ContentId::from_parts(&[&key.0, &view]);
        if header[40..] != checksum.0 || view.get(..3)? != b"FWS" || view[3..8] != source[3..8] {
            return None;
        }
        let compression = swf::read::read_compression_type(source).ok()?;
        let (header, offset) =
            swf::read::read_movie_header(&view[8..], source[3], compression, length as u32).ok()?;
        let tags_offset = offset + 8;
        let id = ContentId::from_parts(&[&view[..tags_offset], &view[tags_offset..]]);
        let scope = MemoryScope::current().manager().shared();
        let bytes = scope.manager().resources::<MovieBytes>().intern(id, || {
            let charge = scope.track(MemoryKind::MappedFile, length as u64);
            Arc::new(MovieBytes {
                file: Vec::new(),
                tags_offset,
                charge: scope.track(MemoryKind::MovieBytes, 0),
                mapping: Some(Arc::new(Mapping {
                    file,
                    view,
                    offset: PREFIX,
                    _charge: charge,
                })),
            })
        });
        Some((header, bytes))
    }

    // Callers hold the directory budget lock while selecting and removing entries.
    fn trim(&self, replaced: Option<&Path>, incoming: u64) -> io::Result<()> {
        let mut entries = Self::entries(&self.directory)?;
        entries.retain(|(_, _, old)| Some(old.as_path()) != replaced);
        let mut used = entries
            .iter()
            .fold(incoming, |sum, (_, bytes, _)| sum.saturating_add(*bytes));
        entries.sort_unstable();
        for (_, len, old) in entries {
            if used <= self.budget {
                break;
            }
            fs::remove_file(old)?;
            used -= len;
        }
        Ok(())
    }

    fn write(&self, path: &Path, key: ContentId, bytes: &[u8]) -> io::Result<()> {
        Self::check_dir(&self.directory)?;
        let incoming = PREFIX + bytes.len() as u64;
        if incoming > self.budget {
            return Err(io::ErrorKind::InvalidData.into());
        }
        let lock = private_lock(&self.directory.join("budget.lock"))?;
        lock.try_lock().map_err(io::Error::from)?;
        if self.host.is_none() {
            self.trim(Some(path), incoming)?;
        }
        let mut temp = ruffle_memory::private_cache::private_tempfile(&self.directory)?;
        temp.write_all(MAGIC)?;
        temp.write_all(&key.0)?;
        temp.write_all(&ContentId::from_parts(&[&key.0, bytes]).0)?;
        temp.write_all(bytes)?;
        if let Some(host) = &self.host {
            let mut pending = Some(temp);
            return host.publish(path, incoming, &mut || {
                pending
                    .take()
                    .ok_or(io::ErrorKind::InvalidInput)?
                    .persist(path)?;
                Ok(())
            });
        }
        temp.persist(path)?;
        Ok(())
    }
}

#[test]
fn snapshots_share_only_decoded_bytes_and_rebuild_the_loader_sandbox() {
    let root = tempfile::tempdir().unwrap();
    let cache = MovieCache::open(root.path()).unwrap();
    let mut data = Vec::new();
    swf::write_swf(
        &swf::Header::default_with_swf_version(10),
        &[swf::Tag::ShowFrame],
        &mut data,
    )
    .unwrap();
    data.resize(96 * 1024, 0);
    data[4..8].copy_from_slice(&(96 * 1024u32).to_le_bytes());
    let load = |name: &str, loader_sandbox_type| {
        cache
            .load_snapshot(
                &data,
                format!("https://example.org/{name}/[[DYNAMIC]]/1"),
                Some(format!("https://example.org/{name}")),
                LoadBytesInfo {
                    loader_sandbox_type,
                },
            )
            .unwrap()
    };
    let first = load("a", SandboxType::LocalWithFile);
    let second = load("b", SandboxType::Remote);
    assert!(first.is_from_bytes() && second.is_from_bytes());
    assert_eq!(first.sandbox_type(), SandboxType::LocalWithFile);
    assert_eq!(second.sandbox_type(), SandboxType::Remote);
    assert_eq!(second.loader_url(), Some("https://example.org/b"));
    assert_eq!(second.url(), "https://example.org/b/[[DYNAMIC]]/1");
    assert_eq!((cache.stats().memory_hits, cache.stats().decodes), (1, 1));
    assert_eq!(MovieCache::usage(root.path()).unwrap(), (0, 0));
}

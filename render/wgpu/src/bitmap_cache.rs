//! Reconstructible cacheAsBitmap targets. Main-thread handles remain thread
//! confined; reclamation and history own native storage and numeric CPU data only.
use crate::{
    Texture,
    gpu_resources::{Device, try_sync_cell},
    gpu_runtime::{OwnerKind, RenderFailure, RenderFailureKind, ResourceOwner},
    render_snapshot::{
        RenderSnapshot, ResourceRecipe, ResourceVersion, SnapshotCommand, SnapshotNode,
    },
    resource_scheduler::{CacheTicket, Reclaim, ReclaimClass, ResourceScheduler},
};
use ruffle_render::{
    backend::BitmapCacheLease,
    bitmap::{BitmapHandle, BitmapHandleImpl, BitmapInfo},
    filters::Filter,
    quality::StageQuality,
    region::{RenderRect, RenderRegion},
};
use std::{
    collections::HashMap,
    hash::{Hash, Hasher},
    sync::{
        Arc, Mutex, OnceLock, Weak,
        atomic::{AtomicU64, Ordering},
    },
};

pub(crate) mod groups;

#[derive(Debug)]
pub struct CacheImage {
    _lifetime: crate::render_snapshot::ResourceLifetime,
    pub owner: ResourceOwner,
    pub device_generation: u64,
    width: u32,
    height: u32,
    weak_self: Weak<Self>,
    version: AtomicU64,
    /// Identical post-filter pixels can have different per-instance owners.
    pub(super) filtered_id: AtomicU64,
    resident: OnceLock<Texture>,
    history: Mutex<Option<History>>,
    mask: OnceLock<Arc<MaskRaster>>,
}
impl BitmapHandleImpl for CacheImage {}
impl CacheImage {
    pub fn new(
        width: u32,
        height: u32,
        device: &Device,
        operations: &crate::render_snapshot::OperationSequence,
    ) -> Result<Arc<Self>, RenderFailure> {
        device.runtime().check_health()?;
        if width == 0
            || height == 0
            || width > device.limits().max_texture_dimension_2d
            || height > device.limits().max_texture_dimension_2d
        {
            return Err(RenderFailure::new(
                RenderFailureKind::Validation,
                "bitmap cache exceeds device texture limits",
            ));
        }
        let owner = device.runtime().issue_owner(OwnerKind::BitmapCache)?;
        let lifetime = operations.create_resource()?;
        Ok(Arc::new_cyclic(|weak| Self {
            _lifetime: lifetime,
            owner,
            device_generation: device.runtime().generation(),
            width,
            height,
            weak_self: weak.clone(),
            version: AtomicU64::new(1),
            filtered_id: AtomicU64::new(0),
            resident: OnceLock::new(),
            history: Mutex::new(None),
            mask: OnceLock::new(),
        }))
    }
    pub fn resolve(&self, device: &Device) -> Result<&Texture, RenderFailure> {
        device.runtime().check_health()?;
        if self.device_generation != device.runtime().generation() {
            return Err(RenderFailure::new(
                RenderFailureKind::Validation,
                "cache belongs to another device",
            ));
        }
        try_sync_cell(&self.resident, || {
            let texture =
                device
                    .with_owner(self.owner)
                    .create_texture(&wgpu::TextureDescriptor {
                        label: Some("cacheAsBitmap"),
                        size: wgpu::Extent3d {
                            width: self.width,
                            height: self.height,
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        usage: wgpu::TextureUsages::TEXTURE_BINDING
                            | wgpu::TextureUsages::COPY_SRC
                            | wgpu::TextureUsages::COPY_DST
                            | wgpu::TextureUsages::RENDER_ATTACHMENT,
                        view_formats: &[],
                    })?;
            let pixels = u64::from(self.width) * u64::from(self.height);
            ruffle_render::profile::work(|work| {
                work.cache_materialized_textures += 1;
                work.cache_materialized_pixels += pixels;
                if self.width <= crate::filtered_tiles::TILE
                    && self.height <= crate::filtered_tiles::TILE
                {
                    work.cache_materialized_small_textures += 1;
                }
            });
            Ok(self.bitmap(texture, Default::default()))
        })
    }
    fn bitmap(
        &self,
        texture: crate::gpu_resources::Texture,
        view: once_cell::sync::OnceCell<crate::gpu_resources::TextureView>,
    ) -> Texture {
        Texture {
            _allocation: ruffle_render::profile::GpuBitmap::new(
                u64::from(self.width) * u64::from(self.height) * 4,
            ),
            texture,
            view,
            batch_source: Default::default(),
            repeating_linear: Default::default(),
            repeating_nearest: Default::default(),
            clamped_linear: Default::default(),
            clamped_nearest: Default::default(),
            access: Default::default(),
            _lifetime: None,
            version: Default::default(),
        }
    }

    pub(super) fn unwritten_size(&self, device: u64) -> Option<(u32, u32)> {
        (self.device_generation == device && self.resident.get().is_none())
            .then_some((self.width, self.height))
    }

    /// A first full write may keep the result of the last pass. Transfer the
    /// checkout itself so a later user of the pool cannot overwrite these pixels.
    /// If a source read resolved this handle first, keep its identity and copy normally.
    pub(super) fn adopt_filter_output(
        &self,
        target: crate::surface::target::CommandTarget,
    ) -> Option<crate::surface::target::CommandTarget> {
        use crate::surface::target::PoolOrArcTexture;
        let texture = target.color_texture();
        let usage = wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::RENDER_ATTACHMENT;
        if !target.owns_pooled_color()
            || texture.width() != self.width
            || texture.height() != self.height
            || texture.format() != wgpu::TextureFormat::Rgba8Unorm
            || texture.sample_count() != 1
            || !texture.usage().contains(usage)
        {
            return Some(target);
        }
        let mut target = Some(target);
        self.resident.get_or_init(|| {
            let PoolOrArcTexture::Pool(entry) = target.take().unwrap().take_color_texture() else {
                unreachable!("checked exclusive color attachment")
            };
            let (texture, view) = entry.into_owned();
            texture.lease().transfer_owner(self.owner);
            view.lease().transfer_owner(self.owner);
            ruffle_render::profile::work(|w| {
                w.offscreen_cache_output_adoptions += 1;
                w.offscreen_cache_adopted_pixels += u64::from(self.width) * u64::from(self.height);
            });
            self.bitmap(texture, view.into())
        });
        target
    }
    pub fn is_resident_on(&self, device: u64) -> bool {
        self.device_generation == device && self.resident.get().is_some()
    }
    pub fn version(&self) -> u64 {
        self.version.load(Ordering::Relaxed)
    }
    pub fn mask_raster(&self, scheduler: &ResourceScheduler) -> Arc<MaskRaster> {
        self.mask
            .get_or_init(|| {
                let cache = Arc::new(MaskRaster::default());
                scheduler.register(ReclaimClass::Cache, cache.clone());
                cache
            })
            .clone()
    }
    pub fn written(&self) -> Result<(), RenderFailure> {
        self.filtered_id.store(0, Ordering::Relaxed);
        if let Some(mask) = self.mask.get() {
            mask.evict_oldest();
        }
        self.version
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_add(1))
            .map(|_| ())
            .map_err(|_| {
                RenderFailure::new(
                    RenderFailureKind::Internal,
                    "cache content version exhausted",
                )
            })
    }
    pub fn retain(
        &self,
        scheduler: &ResourceScheduler,
        index: Option<&Arc<RetainedBitmaps>>,
    ) -> Arc<dyn BitmapCacheLease> {
        let bytes = u64::from(self.width) * u64::from(self.height) * 4;
        let entry = scheduler
            .admit(ReclaimClass::Cache, bytes)
            .and_then(|ticket| Some((self.weak_self.upgrade()?, ticket)));
        if let Some(index) = index {
            return index.lease(entry);
        }
        let lease = Arc::new(Retained {
            entry: Mutex::new(entry.map(|(image, ticket)| RetainedImage {
                image,
                _ticket: ticket,
                last_use: scheduler.tick(),
            })),
            scheduler: scheduler.clone(),
        });
        scheduler.register(ReclaimClass::Cache, lease.clone());
        lease
    }
    pub fn prepare_redraw(
        &self,
        snapshot: &RenderSnapshot,
        clear: swf::Color,
        quality: StageQuality,
        filters: &[Filter],
        scheduler: &ResourceScheduler,
    ) -> (RenderRegion, Option<History>) {
        let mut next = History::capture(snapshot, clear, quality, filters);
        let previous = self
            .history
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        let dirty = match (previous.as_ref(), next.as_ref()) {
            (Some(old), Some(new)) => old.changed(new),
            _ => RenderRegion::Full,
        };
        drop(previous);
        if let Some(history) = next.as_mut() {
            history.ticket = scheduler.admit(ReclaimClass::Cache, history.bytes());
            if history.ticket.is_none() {
                next = None;
            }
        }
        (dirty, next)
    }
    pub fn finish_redraw(&self, history: Option<History>) {
        *self
            .history
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = history;
    }
}

/// Single-input alpha masks reproduce the original intermediate's MSAA and
/// unorm rounding by retaining its actual resolved pixels.
#[derive(Clone, Debug, PartialEq)]
pub struct MaskKey {
    pub version: u64,
    pub output: RenderRect,
    pub quality: StageQuality,
    pub transform: ruffle_render::transform::Transform,
    pub source: ruffle_render::bitmap::PixelRegion,
    pub snapping: ruffle_render::bitmap::PixelSnapping,
    pub smoothing: bool,
}

type MaskTexture = (
    crate::gpu_resources::Texture,
    crate::gpu_resources::TextureView,
);

#[derive(Debug)]
struct MaskEntry {
    key: MaskKey,
    resident: Option<(MaskTexture, CacheTicket, u64)>,
}
#[derive(Debug, Default)]
pub struct MaskRaster(Mutex<Option<MaskEntry>>);

impl MaskRaster {
    pub fn lookup(
        &self,
        key: &MaskKey,
        scheduler: &ResourceScheduler,
    ) -> (Option<MaskTexture>, Option<CacheTicket>) {
        let bytes = u64::from(key.output.width) * u64::from(key.output.height) * 4;
        let mut state = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(entry) = state.as_mut()
            && entry.key == *key
        {
            if let Some((texture, _, used)) = &mut entry.resident {
                *used = scheduler.tick();
                return (Some(texture.clone()), None);
            }
            drop(state);
            return (None, scheduler.admit(ReclaimClass::Cache, bytes));
        }
        // Wait for a second identical placement before admitting a pooled
        // texture. Moving or continuously redrawn masks stay transient.
        let previous = state.replace(MaskEntry {
            key: key.clone(),
            resident: None,
        });
        drop(state);
        drop(previous);
        (None, None)
    }

    pub fn store(
        &self,
        key: &MaskKey,
        texture: MaskTexture,
        ticket: CacheTicket,
        scheduler: &ResourceScheduler,
    ) {
        let mut state = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(entry) = state.as_mut()
            && entry.key == *key
        {
            entry.resident = Some((texture, ticket, scheduler.tick()));
        }
    }
}

impl Reclaim for MaskRaster {
    fn oldest(&self) -> Option<u64> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()?
            .resident
            .as_ref()
            .map(|r| r.2)
    }

    fn evict_oldest(&self) -> bool {
        let removed = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_mut()
            .and_then(|entry| entry.resident.take());
        removed.is_some()
    }
}

#[derive(Debug)]
struct RetainedImage {
    image: Arc<CacheImage>,
    _ticket: CacheTicket,
    last_use: u64,
}
impl RetainedImage {
    fn bitmap(&mut self, scheduler: &ResourceScheduler) -> BitmapInfo {
        self.last_use = scheduler.tick();
        BitmapInfo {
            width: self.image.width,
            height: self.image.height,
            handle: BitmapHandle(self.image.clone()),
        }
    }
}

#[derive(Debug)]
struct Retained {
    entry: Mutex<Option<RetainedImage>>,
    scheduler: ResourceScheduler,
}
impl BitmapCacheLease for Retained {
    fn bitmap(&self) -> Option<BitmapInfo> {
        let mut entry = self
            .entry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Some(entry.as_mut()?.bitmap(&self.scheduler))
    }
}
impl Reclaim for Retained {
    fn oldest(&self) -> Option<u64> {
        self.entry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .map(|e| e.last_use)
    }
    fn evict_oldest(&self) -> bool {
        let entry = self
            .entry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        entry.is_some()
    }
}

/// All display leases in this renderer expose their oldest image through a
/// single budget hook. Dropping a lease still releases its image immediately.
#[derive(Debug)]
pub(super) struct RetainedBitmaps {
    state: parking_lot::Mutex<RetainedState>,
    scheduler: ResourceScheduler,
}

#[derive(Debug)]
struct RetainedState {
    entries: lru::LruCache<u64, RetainedImage>,
    recent_frames: [u64; 4],
    stale_before: u64,
}

impl RetainedBitmaps {
    pub fn new(scheduler: &ResourceScheduler) -> Arc<Self> {
        let cache = Arc::new(Self {
            state: parking_lot::Mutex::new(RetainedState {
                entries: lru::LruCache::unbounded(),
                recent_frames: [0; 4],
                stale_before: 0,
            }),
            scheduler: scheduler.clone(),
        });
        scheduler.register(ReclaimClass::Cache, cache.clone());
        cache
    }

    pub fn begin_frame(&self, repeated_tiles: bool, trim_cold: bool) {
        let mut state = self.state.lock();
        state.stale_before = if repeated_tiles || trim_cold {
            state.recent_frames[0]
        } else {
            0
        };
        state.recent_frames.rotate_left(1);
        state.recent_frames[3] = self.scheduler.tick();
        if trim_cold {
            // Do not require a new lease to make progress after a scene
            // change. Limit destruction and keep it outside the index lock.
            let mut removed = smallvec::SmallVec::<[RetainedImage; 8]>::new();
            while removed.len() < 8
                && let Some((_, image)) = state.take_cold_entry()
            {
                removed.push(image);
            }
            drop(state);
            ruffle_render::profile::work(|w| {
                w.cache_cold_retirements += removed.len() as u64;
                w.cache_cold_retired_bytes +=
                    removed.iter().map(|r| r._ticket.bytes()).sum::<u64>();
            });
        }
    }

    fn lease(
        self: &Arc<Self>,
        entry: Option<(Arc<CacheImage>, CacheTicket)>,
    ) -> Arc<dyn BitmapCacheLease> {
        let mut state = self.state.lock();
        let id = self.scheduler.tick();
        if let Some((image, ticket)) = entry {
            state.entries.put(
                id,
                RetainedImage {
                    image,
                    _ticket: ticket,
                    last_use: id,
                },
            );
        }
        // Animations can remove dozens of cached display objects each frame.
        // Retire at most one cold lease per new lease instead of leaving their
        // native image destruction to the next GC sweep. Recorded draws own
        // their handles independently, and a returning display can redraw.
        let removed = state.take_cold_entry();
        drop(state);
        if let Some((_, image)) = removed {
            ruffle_render::profile::work(|w| {
                w.cache_cold_retirements += 1;
                w.cache_cold_retired_bytes += image._ticket.bytes();
            });
        }
        Arc::new(IndexedLease {
            cache: self.clone(),
            id,
        })
    }
}
impl RetainedState {
    fn take_cold_entry(&mut self) -> Option<(u64, RetainedImage)> {
        if self.entries.peek_lru()?.1.last_use >= self.stale_before {
            return None;
        }
        self.entries.pop_lru()
    }
}
impl Reclaim for RetainedBitmaps {
    fn oldest(&self) -> Option<u64> {
        self.state
            .lock()
            .entries
            .peek_lru()
            .map(|(_, image)| image.last_use)
    }

    fn evict_oldest(&self) -> bool {
        let removed = self.state.lock().entries.pop_lru();
        removed.is_some()
    }
}

#[derive(Debug)]
struct IndexedLease {
    cache: Arc<RetainedBitmaps>,
    id: u64,
}
impl BitmapCacheLease for IndexedLease {
    fn bitmap(&self) -> Option<BitmapInfo> {
        Some(
            self.cache
                .state
                .lock()
                .entries
                .get_mut(&self.id)?
                .bitmap(&self.cache.scheduler),
        )
    }
}
impl Drop for IndexedLease {
    fn drop(&mut self) {
        // Resource destruction may enter the scheduler. Release the index lock first.
        let removed = self.cache.state.lock().entries.pop(&self.id);
        drop(removed);
    }
}

const MAX_HISTORY_NODES: usize = 4096;
const HISTORY_BYTES: u64 = 2 * 1024 * 1024;
#[derive(Clone, Debug, PartialEq)]
pub(super) enum FilterKey {
    Matrix(swf::ColorMatrixFilter),
    Blur(swf::BlurFilter),
    Glow(swf::GlowFilter),
    Shadow(swf::DropShadowFilter),
    Bevel(swf::BevelFilter),
}
impl Hash for FilterKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match self {
            Self::Matrix(matrix) => {
                for v in matrix.matrix {
                    // A matrix containing -0.0 compares equal to one containing +0.0.
                    let bits = if v == 0.0 { 0 } else { v.to_bits() };
                    bits.hash(state);
                }
            }
            Self::Blur(filter) => filter.hash(state),
            Self::Glow(filter) => filter.hash(state),
            Self::Shadow(filter) => filter.hash(state),
            Self::Bevel(filter) => filter.hash(state),
        }
    }
}
impl FilterKey {
    pub(super) fn capture(filter: &Filter) -> Option<Self> {
        Some(match filter {
            Filter::ColorMatrixFilter(f) => Self::Matrix(f.clone()),
            Filter::BlurFilter(f) => Self::Blur(f.clone()),
            Filter::GlowFilter(f) => Self::Glow(f.clone()),
            Filter::DropShadowFilter(f) => Self::Shadow(f.clone()),
            Filter::BevelFilter(f) => Self::Bevel(f.clone()),
            _ => return None,
        })
    }
}
#[derive(Debug)]
pub struct History {
    ticket: Option<CacheTicket>,
    nodes: Vec<SnapshotNode>,
    dependencies: HashMap<ResourceVersion, Vec<ResourceVersion>>,
    clear: swf::Color,
    quality: StageQuality,
    filters: Vec<FilterKey>,
}
impl History {
    fn capture(
        snapshot: &RenderSnapshot,
        clear: swf::Color,
        quality: StageQuality,
        filters: &[Filter],
    ) -> Option<Self> {
        let mut nodes = Vec::new();
        fn flatten(input: &[SnapshotNode], nodes: &mut Vec<SnapshotNode>) -> Option<()> {
            for node in input {
                if nodes.len() >= MAX_HISTORY_NODES || node.region == RenderRegion::Full {
                    return None;
                }
                match &node.command {
                    SnapshotCommand::Shared(children) => flatten(children, nodes)?,
                    SnapshotCommand::Bitmap { .. }
                    | SnapshotCommand::Shape { .. }
                    | SnapshotCommand::BitmapRect { .. }
                    | SnapshotCommand::Rect { .. }
                    | SnapshotCommand::Line { .. } => nodes.push(node.clone()),
                    // Stencil, ancestor Layer, shaders and Stage3D are indivisible
                    // dependency scopes. Preserve their entire valid coverage.
                    _ => return None,
                }
            }
            Some(())
        }
        flatten(&snapshot.commands, &mut nodes)?;
        let filters = filters
            .iter()
            .map(FilterKey::capture)
            .collect::<Option<Vec<_>>>()?;
        let dependencies: HashMap<_, _> = snapshot
            .recipes
            .iter()
            .filter_map(|recipe| match recipe {
                ResourceRecipe::Shape {
                    resource, bitmaps, ..
                } => Some((
                    *resource,
                    bitmaps
                        .iter()
                        .map(|(_, version)| *version)
                        .collect::<Vec<_>>(),
                )),
                _ => None,
            })
            .collect();
        let entries = nodes.len()
            + dependencies.len()
            + dependencies.values().map(Vec::len).sum::<usize>()
            + filters.len();
        if entries > MAX_HISTORY_NODES {
            return None;
        }
        let history = Self {
            ticket: None,
            nodes,
            dependencies,
            clear,
            quality,
            filters,
        };
        (history.bytes() <= HISTORY_BYTES).then_some(history)
    }
    fn bytes(&self) -> u64 {
        (std::mem::size_of::<Self>()
            + self.nodes.capacity() * std::mem::size_of::<SnapshotNode>()
            + self.filters.capacity() * std::mem::size_of::<FilterKey>()
            + self.dependencies.capacity()
                * (std::mem::size_of::<(ResourceVersion, Vec<ResourceVersion>)>() + 16)
            + self
                .dependencies
                .values()
                .map(|v| v.capacity() * std::mem::size_of::<ResourceVersion>())
                .sum::<usize>()) as u64
    }
    fn changed(&self, next: &Self) -> RenderRegion {
        if self.clear != next.clear || self.quality != next.quality || self.filters != next.filters
        {
            return RenderRegion::Full;
        }
        let mut dirty = RenderRegion::Empty;
        for index in 0..self.nodes.len().max(next.nodes.len()) {
            let old = self.nodes.get(index);
            let new = next.nodes.get(index);
            let dependency_changed = new.is_some_and(|node| match node.command {
                SnapshotCommand::Shape { resource, .. } => {
                    self.dependencies.get(&resource) != next.dependencies.get(&resource)
                }
                _ => false,
            });
            if old != new || dependency_changed {
                if let Some(node) = old {
                    dirty = dirty.union(node.region);
                }
                if let Some(node) = new {
                    dirty = dirty.union(node.region);
                }
            }
        }
        dirty
    }
}

pub fn filter_regions(
    dirty: RenderRect,
    valid: RenderRect,
    filters: &[Filter],
) -> (RenderRect, RenderRect) {
    let array = |r: RenderRect| {
        [
            i64::from(r.x),
            i64::from(r.y),
            i64::from(r.x + r.width),
            i64::from(r.y + r.height),
        ]
    };
    let rect = |r: [i64; 4]| RenderRect {
        x: r[0] as u32,
        y: r[1] as u32,
        width: (r[2] - r[0]) as u32,
        height: (r[3] - r[1]) as u32,
    };
    let graph = crate::filters::graph::FilterGraph::new(filters, true);
    let output = graph.affected_output(array(dirty), array(valid));
    let input = graph.required_input(output, array(valid));
    (rect(input), rect(output))
}

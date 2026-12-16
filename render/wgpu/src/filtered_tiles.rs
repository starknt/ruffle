//! Exact post-filter pixels for repeating small, single-draw animations.
//! The atlas owns no Flash objects, meshes, source bitmaps or writable targets.
use crate::{
    bitmap_cache::FilterKey,
    gpu_resources::{CommandEncoder, Device, Texture},
    gpu_runtime::RenderFailure,
    render_snapshot::{PreparedSnapshot, ResourceVersion, SnapshotCommand},
    resource_scheduler::{CacheTicket, Reclaim, ReclaimClass, ResourceScheduler},
};
use lru::LruCache;
use parking_lot::Mutex;
use ruffle_render::{filters::Filter, quality::StageQuality};
use smallvec::SmallVec;
use std::{hash::BuildHasher, sync::Arc};

pub(super) const TILE: u32 = 32;
const PAGE_SIDE: u32 = 512;
const COLUMNS: u32 = PAGE_SIDE / TILE;
const SLOTS_PER_PAGE: usize = (COLUMNS * COLUMNS) as usize;
const MAX_PAGES: usize = 16;
const MAX_FILTERS: usize = 3;
pub(super) const BUSY_DRAWS: usize = 8;
const QUIET_FRAMES: u32 = 120;

// An index collision only replaces a slot. Full command and filter equality
// below decides whether it is safe to copy the pixels.
#[derive(Clone, Copy, Hash, Eq, PartialEq)]
struct TileKey {
    resource: ResourceVersion,
    linear: [u32; 4],
    translation: [i32; 2],
    size: [u32; 2],
    filter_hash: u64,
}

#[derive(PartialEq)]
struct TileDraw {
    key: TileKey,
    command: SnapshotCommand,
    clear: swf::Color,
    quality: StageQuality,
    samples: u32,
}

// A lookup needs at most three filters. Stored tiles keep only their actual
// filter chain; the inline lookup capacity never increases an atlas slot.
pub(super) struct Input<F = SmallVec<[FilterKey; MAX_FILTERS]>> {
    draw: TileDraw,
    filters: F,
}

impl Input {
    pub fn capture(
        prepared: &PreparedSnapshot,
        filters: &[Filter],
        clear: swf::Color,
        quality: StageQuality,
        samples: u32,
        width: u32,
        height: u32,
    ) -> Option<Self> {
        if width > TILE || height > TILE || !(1..=MAX_FILTERS).contains(&filters.len()) {
            return None;
        }
        let command = prepared.single_tile_draw()?;
        let (resource, transform) = match command {
            SnapshotCommand::Shape {
                resource,
                transform,
            }
            | SnapshotCommand::Bitmap {
                resource,
                transform,
                ..
            } => (*resource, transform),
            _ => return None,
        };
        if transform.perspective_projection.is_some() || transform.tz != 0.0 {
            return None;
        }
        let filters = filters
            .iter()
            .map(FilterKey::capture)
            .collect::<Option<SmallVec<_>>>()?;
        let m = transform.matrix;
        Some(Self {
            draw: TileDraw {
                key: TileKey {
                    resource,
                    linear: [m.a, m.b, m.c, m.d].map(f32::to_bits),
                    translation: [m.tx.get(), m.ty.get()],
                    size: [width, height],
                    filter_hash: fnv::FnvBuildHasher::default().hash_one(&filters),
                },
                command: command.clone(),
                clear,
                quality,
                samples,
            },
            filters,
        })
    }

    fn into_stored(self) -> Input<Vec<FilterKey>> {
        Input {
            draw: self.draw,
            filters: self.filters.into_vec(),
        }
    }

    fn matches(&self, stored: &Input<Vec<FilterKey>>) -> bool {
        self.draw == stored.draw && self.filters.as_slice() == stored.filters.as_slice()
    }
}

struct Page {
    // Reverse index: only touch slots in the retired page and the moved tail.
    keys: Vec<TileKey>,
    last_use: u64,
    hits: u64,
    texture: Texture,
    _budget: CacheTicket,
}

impl Page {
    fn try_new(
        device: &Device,
        scheduler: &ResourceScheduler,
    ) -> Result<Option<Self>, RenderFailure> {
        if device.limits().max_texture_dimension_2d < PAGE_SIDE {
            return Ok(None);
        }
        let texture_bytes = u64::from(PAGE_SIDE) * u64::from(PAGE_SIDE) * 4;
        let metadata = SLOTS_PER_PAGE
            * (size_of::<Input<Vec<FilterKey>>>()
                + 2 * size_of::<TileKey>()
                + MAX_FILTERS * size_of::<FilterKey>()
                + 128);
        let Some(ticket) =
            scheduler.admit_optional(ReclaimClass::Cache, texture_bytes + metadata as u64)
        else {
            return Ok(None);
        };
        let texture = device.try_create_cache_texture(&wgpu::TextureDescriptor {
            label: Some("Small filtered draws"),
            size: wgpu::Extent3d {
                width: PAGE_SIDE,
                height: PAGE_SIDE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        })?;
        Ok(texture.map(|texture| Self {
            keys: Vec::with_capacity(SLOTS_PER_PAGE),
            last_use: scheduler.tick(),
            hits: 0,
            texture,
            _budget: ticket,
        }))
    }
}

struct Atlas {
    pages: Vec<Page>,
    slots: LruCache<TileKey, (Input<Vec<FilterKey>>, usize, u64)>,
}

impl Atlas {
    fn evict_page(&mut self) -> Option<Page> {
        let (index, _) = self
            .pages
            .iter()
            .enumerate()
            .min_by_key(|(_, p)| (p.last_use, p.hits))?;
        let retired = self.pages.swap_remove(index);
        for key in &retired.keys {
            self.slots.pop(key);
        }
        if let Some(moved) = self.pages.get(index) {
            for (offset, key) in moved.keys.iter().enumerate() {
                self.slots.peek_mut(key).expect("resident tile").1 =
                    index * SLOTS_PER_PAGE + offset;
            }
        }
        Some(retired)
    }

    fn allocate_slot(&mut self, key: TileKey) -> usize {
        if let Some((_, slot, _)) = self.slots.pop(&key) {
            return slot;
        }
        if let Some((index, page)) = self
            .pages
            .iter_mut()
            .enumerate()
            .find(|(_, page)| page.keys.len() < SLOTS_PER_PAGE)
        {
            let slot = index * SLOTS_PER_PAGE + page.keys.len();
            page.keys.push(key);
            return slot;
        }
        let slot = self.slots.pop_lru().expect("full atlas").1.1;
        self.pages[slot / SLOTS_PER_PAGE].keys[slot % SLOTS_PER_PAGE] = key;
        slot
    }
}

impl Reclaim for Mutex<Option<Atlas>> {
    fn oldest(&self) -> Option<u64> {
        self.lock().as_ref()?.pages.iter().map(|p| p.last_use).min()
    }
    fn try_trim(&self, before: u64) -> u64 {
        let Some(mut state) = self.try_lock() else {
            return 0;
        };
        let Some(atlas) = state.as_mut() else {
            return 0;
        };
        if !atlas.pages.iter().any(|p| p.last_use < before) {
            return 0;
        }
        let retired = atlas.evict_page();
        if atlas.pages.is_empty() {
            *state = None;
        }
        drop(state);
        retired.map_or(0, |page| page._budget.bytes())
    }
    fn evict_oldest(&self) -> bool {
        let mut state = self.lock();
        let Some(atlas) = state.as_mut() else {
            return false;
        };
        let page = atlas.evict_page();
        if atlas.pages.is_empty() {
            *state = None;
        }
        drop(state);
        page.is_some()
    }
}

pub(super) struct FilteredTiles {
    atlas: Arc<Mutex<Option<Atlas>>>,
    scheduler: ResourceScheduler,
    draws: usize,
    hits: usize,
    attempted_page: bool,
    quiet: u32,
}

impl FilteredTiles {
    pub fn new(scheduler: &ResourceScheduler) -> Self {
        let atlas = Arc::new(Mutex::new(None));
        scheduler.register(ReclaimClass::Cache, atlas.clone());
        Self {
            atlas,
            scheduler: scheduler.clone(),
            draws: 0,
            hits: 0,
            attempted_page: false,
            quiet: 0,
        }
    }

    /// Return whether the preceding frame actually reused a batch of filtered draws.
    pub fn begin_frame(&mut self) -> bool {
        if self.draws >= BUSY_DRAWS {
            self.quiet = 0;
        } else {
            self.quiet = self.quiet.saturating_add(1);
        }
        if self.quiet >= QUIET_FRAMES {
            self.atlas.evict_oldest();
        }
        self.draws = 0;
        self.attempted_page = false;
        std::mem::take(&mut self.hits) >= BUSY_DRAWS
    }

    pub fn replay(
        &mut self,
        input: &Input,
        destination: &Texture,
        encoder: &mut CommandEncoder,
    ) -> Option<u64> {
        self.draws += 1;
        let mut state = self.atlas.lock();
        let atlas = state.as_mut()?;
        let (stored, slot, id) = atlas.slots.get(&input.draw.key)?;
        if !input.matches(stored) {
            return None;
        }
        self.hits += 1;
        copy(
            encoder,
            &atlas.pages[*slot / SLOTS_PER_PAGE].texture,
            origin(*slot),
            destination,
            wgpu::Origin3d::ZERO,
            input.draw.key.size,
        );
        let page = &mut atlas.pages[*slot / SLOTS_PER_PAGE];
        page.last_use = self.scheduler.tick();
        page.hits = page.hits.saturating_add(1);
        Some(*id)
    }

    pub fn store(
        &mut self,
        input: Input,
        source: &Texture,
        device: &Device,
        encoder: &mut CommandEncoder,
    ) -> Result<Option<u64>, RenderFailure> {
        let key = input.draw.key;
        let mut state = self.atlas.lock();
        if self.draws >= BUSY_DRAWS
            && !self.attempted_page
            && state.as_ref().is_none_or(|atlas| {
                atlas.pages.len() < MAX_PAGES
                    && atlas.slots.len() == atlas.pages.len() * SLOTS_PER_PAGE
                    && !atlas.slots.contains(&key)
            })
        {
            self.attempted_page = true;
            // A trim can release the atlas during allocation. Recheck under the lock.
            drop(state);
            let page = Page::try_new(device, &self.scheduler)?;
            state = self.atlas.lock();
            if let Some(page) = page {
                state
                    .get_or_insert_with(|| Atlas {
                        pages: Vec::new(),
                        slots: LruCache::unbounded(),
                    })
                    .pages
                    .push(page);
            }
        }
        let Some(atlas) = state.as_mut() else {
            return Ok(None);
        };
        let slot = atlas.allocate_slot(key);
        copy(
            encoder,
            source,
            wgpu::Origin3d::ZERO,
            &atlas.pages[slot / SLOTS_PER_PAGE].texture,
            origin(slot),
            key.size,
        );
        let id = self
            .scheduler
            .tick()
            .checked_add(1)
            .expect("tile identity exhausted");
        atlas.slots.put(key, (input.into_stored(), slot, id));
        atlas.pages[slot / SLOTS_PER_PAGE].last_use = self.scheduler.tick();
        Ok(Some(id))
    }
}

fn origin(slot: usize) -> wgpu::Origin3d {
    wgpu::Origin3d {
        x: slot as u32 % COLUMNS * TILE,
        y: (slot % SLOTS_PER_PAGE) as u32 / COLUMNS * TILE,
        z: 0,
    }
}

#[cfg(test)]
fn test_input(last_bias: f32) -> Input {
    let resource = ResourceVersion {
        key: crate::render_snapshot::ResourceKey::Recipe {
            device: 1,
            owner: Default::default(),
        },
        version: 1,
    };
    Input {
        draw: TileDraw {
            key: TileKey {
                resource,
                linear: [1.0f32.to_bits(), 0, 0, 1.0f32.to_bits()],
                translation: [0, 0],
                size: [16, 16],
                filter_hash: 7,
            },
            command: SnapshotCommand::Shape {
                resource,
                transform: Default::default(),
            },
            clear: swf::Color::TRANSPARENT,
            quality: StageQuality::High,
            samples: 4,
        },
        filters: SmallVec::from_buf([0.0, 0.0, last_bias].map(|bias| {
            let mut filter = swf::ColorMatrixFilter::default();
            filter.matrix[4] = bias;
            FilterKey::Matrix(filter)
        })),
    }
}

#[test]
fn equal_tile_hashes_still_compare_the_entire_filter_chain() {
    let query = test_input;
    let stored = query(0.0).into_stored();
    assert!(query(0.0).matches(&stored));
    assert!(!query(128.0).matches(&stored));
}

fn copy(
    encoder: &mut CommandEncoder,
    source: &Texture,
    from: wgpu::Origin3d,
    destination: &Texture,
    to: wgpu::Origin3d,
    size: [u32; 2],
) {
    encoder.copy_texture_to_texture(
        wgpu::TexelCopyTextureInfo {
            origin: from,
            ..source.as_image_copy()
        },
        wgpu::TexelCopyTextureInfo {
            origin: to,
            ..destination.as_image_copy()
        },
        wgpu::Extent3d {
            width: size[0],
            height: size[1],
            depth_or_array_layers: 1,
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_filter_chains_with_signed_zero_have_the_same_tile_hash() {
        let matrix = swf::ColorMatrixFilter::default();
        let mut signed = matrix.clone();
        signed.matrix[1] = -0.0;
        let a = [FilterKey::Matrix(matrix)];
        let b = [FilterKey::Matrix(signed)];
        assert_eq!(a, b);
        let hash = fnv::FnvBuildHasher::default();
        assert_eq!(hash.hash_one(&a), hash.hash_one(&b));
    }
}

#[test]
#[ignore = "requires a Vulkan adapter"]
fn pressure_evicts_one_page_not_the_whole_atlas() {
    let device = crate::gpu_resources::tests::device(64 << 20);
    let scheduler = ResourceScheduler::new(0, 32 << 20);
    let tiles = FilteredTiles::new(&scheduler);
    let pages = (0..2)
        .map(|_| Page::try_new(&device, &scheduler).unwrap().unwrap())
        .collect();
    let mut atlas = Atlas {
        pages,
        slots: LruCache::unbounded(),
    };
    let mut key = test_input(0.0).draw.key;
    for index in 0..=SLOTS_PER_PAGE {
        let mut input = test_input(0.);
        input.draw.key.translation[0] = index as i32;
        key = input.draw.key;
        let slot = atlas.allocate_slot(key);
        atlas
            .slots
            .put(key, (input.into_stored(), slot, index as u64));
    }
    *tiles.atlas.lock() = Some(atlas);
    let before = scheduler.bytes(ReclaimClass::Cache);
    assert!(scheduler.evict_one(ReclaimClass::Cache));
    assert_eq!(scheduler.bytes(ReclaimClass::Cache), before / 2);
    {
        let mut state = tiles.atlas.lock();
        let atlas = state.as_mut().unwrap();
        assert_eq!(atlas.slots.len(), 1);
        assert_eq!(atlas.slots.peek(&key).unwrap().1, 0);
        assert_eq!(atlas.slots.peek(&key).unwrap().2, SLOTS_PER_PAGE as u64);
        assert_eq!(atlas.allocate_slot(test_input(0.).draw.key), 1);
    }
    assert!(scheduler.evict_one(ReclaimClass::Cache));
    assert_eq!(scheduler.bytes(ReclaimClass::Cache), 0);
}

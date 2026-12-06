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
const BUSY_DRAWS: usize = 8;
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
                + size_of::<TileKey>()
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
            texture,
            _budget: ticket,
        }))
    }
}

struct Atlas {
    pages: Vec<Page>,
    slots: LruCache<TileKey, (Input<Vec<FilterKey>>, usize, u64)>,
    last_use: u64,
}

impl Reclaim for Mutex<Option<Atlas>> {
    fn oldest(&self) -> Option<u64> {
        self.lock().as_ref().map(|a| a.last_use)
    }
    fn evict_oldest(&self) -> bool {
        self.lock().take().is_some()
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
        if self.quiet == QUIET_FRAMES {
            self.atlas.lock().take();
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
        atlas.last_use = self.scheduler.tick();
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
                        last_use: self.scheduler.tick(),
                    })
                    .pages
                    .push(page);
            }
        }
        let Some(atlas) = state.as_mut() else {
            return Ok(None);
        };
        let slot = if let Some((_, slot, _)) = atlas.slots.pop(&key) {
            slot
        } else if atlas.slots.len() == atlas.pages.len() * SLOTS_PER_PAGE {
            atlas.slots.pop_lru().unwrap().1.1
        } else {
            atlas.slots.len()
        };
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
        atlas.last_use = self.scheduler.tick();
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

#[test]
fn equal_tile_hashes_still_compare_the_entire_filter_chain() {
    let resource = ResourceVersion {
        key: crate::render_snapshot::ResourceKey::Recipe {
            device: 1,
            owner: Default::default(),
        },
        version: 1,
    };
    let query = |last_bias: f32| Input {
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
    };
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

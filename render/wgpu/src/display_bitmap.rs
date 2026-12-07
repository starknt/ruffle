//! Optional display-list sampling. Writable handles and readback resolve through
//! the original bitmap; only a stage-owned surface can request a derived view.
pub use crate::render_snapshot::{ResourceKey, ResourceVersion};
pub use crate::resource_scheduler::{CacheTicket, Reclaim, ReclaimClass, ResourceScheduler};
use crate::{bitmap_recipe::BitmapRecipe, gpu_resources, gpu_runtime::RenderFailure};
pub use ruffle_render::backend::BitmapUsage;
use ruffle_render::bitmap::BitmapHandle;
pub use ruffle_render::transform::{DisplayClassifier, DisplayObjectInfo, DisplayTarget};
use std::{
    any::Any,
    sync::{Arc, Weak},
};

#[derive(Clone, Debug)]
pub struct Source {
    recipe: Weak<BitmapRecipe>,
    pub version: ResourceVersion,
    pub size: [u32; 2],
    pub usage: BitmapUsage,
    pub detail: Option<BitmapDetail>,
    pub target: Option<DisplayTarget>,
    pub content: Option<[u8; 32]>,
    raster: Option<gpu_resources::Texture>,
}

/// Bounded samples of the original pixels taken while they are CPU-resident.
#[derive(Clone, Copy, Debug)]
pub struct BitmapDetail {
    pub transparent: u8,
    pub edges: u8,
}
impl Source {
    pub(crate) fn for_handle(handle: &BitmapHandle) -> Option<Self> {
        let recipe = (handle.0.as_ref() as &dyn Any).downcast_ref::<BitmapRecipe>()?;
        if recipe.usage == BitmapUsage::Excluded {
            return None;
        }
        Some(Self {
            recipe: recipe.weak_self.clone(),
            version: ResourceVersion {
                key: ResourceKey::Recipe {
                    device: recipe.device_generation,
                    owner: recipe.owner,
                },
                version: recipe.version(),
            },
            size: [recipe.width, recipe.height],
            usage: recipe.usage,
            detail: recipe.detail,
            target: None,
            content: recipe.symbol.get().map(|s| s.0.content.0),
            raster: None,
        })
    }
    pub(crate) fn targeted(
        handle: &BitmapHandle,
        original: &gpu_resources::Texture,
        target: DisplayTarget,
    ) -> Option<Self> {
        if target.rasterized {
            if !(handle.0.as_ref() as &dyn Any).is::<crate::bitmap_cache::CacheImage>() {
                return None;
            }
            return Some(Self {
                recipe: Weak::new(),
                version: ResourceVersion {
                    key: ResourceKey::Native(original.lease().id()),
                    version: 1,
                },
                size: [original.width(), original.height()],
                usage: BitmapUsage::Symbol,
                target: Some(target),
                content: None,
                detail: None,
                raster: Some(original.clone()),
            });
        }
        let mut source = Self::for_handle(handle)?;
        source.target = Some(target);
        Some(source)
    }
    pub fn release_raster(&mut self) {
        self.raster = None;
    }
    pub fn current(&self) -> bool {
        if self.target.is_some_and(|t| t.rasterized) {
            return true;
        }
        self.recipe
            .upgrade()
            .is_some_and(|r| r.version() == self.version.version)
    }
    pub fn resolve(
        &self,
        device: &gpu_resources::Device,
    ) -> Result<Option<gpu_resources::Texture>, RenderFailure> {
        if let Some(texture) = &self.raster {
            return Ok(Some(texture.clone()));
        }
        let Some(r) = self
            .recipe
            .upgrade()
            .filter(|r| r.version() == self.version.version)
        else {
            return Ok(None);
        };
        Ok(Some(r.resolve(device)?.texture.clone()))
    }
    pub(crate) fn refresh(&self) -> Option<Self> {
        let r = self.recipe.upgrade()?;
        let mut source = self.clone();
        source.version.version = r.version();
        Some(source)
    }
}

#[derive(Clone, Debug)]
pub struct DisplaySample {
    pub texture: Arc<crate::Texture>,
    /// Bounds of the original full image in the backing texture, in normalized coordinates.
    pub uv: [f32; 4],
}
impl DisplaySample {
    pub fn full(texture: gpu_resources::Texture) -> Result<Self, RenderFailure> {
        let view = texture.create_view(&Default::default())?;
        Ok(Self {
            texture: Arc::new(crate::Texture {
                _allocation: ruffle_render::profile::GpuBitmap::new(
                    u64::from(texture.width()) * u64::from(texture.height()) * 4,
                ),
                texture,
                view: view.into(),
                batch_source: Default::default(),
                repeating_linear: Default::default(),
                repeating_nearest: Default::default(),
                clamped_linear: Default::default(),
                clamped_nearest: Default::default(),
                access: Default::default(),
                _lifetime: None,
                version: Default::default(),
            }),
            uv: [0., 0., 1., 1.],
        })
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Sampling {
    Direct,
    ClampedFill,
    RepeatingFill,
}
pub trait DisplayBitmapEnhancer: std::fmt::Debug + Send + Sync {
    fn classifier(&self) -> Option<DisplayClassifier> {
        None
    }
    fn enabled(&self) -> bool;
    fn revision(&self) -> u64;
    fn sample(
        &self,
        source: Source,
        scale: f32,
        sampling: Sampling,
        encoder: &mut gpu_resources::CommandEncoder,
    ) -> Result<Option<DisplaySample>, RenderFailure>;
    fn finish_frame(
        &self,
        encoder: &mut gpu_resources::CommandEncoder,
    ) -> Result<(), RenderFailure>;
}

/// A timeline index alone does not prove a vector pose is unchanged. Hash
/// the actual immutable geometry owners, transforms and mask order. Decline
/// nested caches, filters, mutable fills and other dynamic content.
pub(crate) fn raster_key(commands: &ruffle_render::commands::CommandList) -> Option<u64> {
    use ruffle_render::commands::Command;
    use std::hash::{Hash, Hasher};
    let mut state = std::hash::DefaultHasher::new();
    for command in commands.iter() {
        std::mem::discriminant(command).hash(&mut state);
        match command {
            Command::RenderShape { shape, transform } => {
                let shape = (shape.0.as_ref() as &dyn Any)
                    .downcast_ref::<crate::shape_recipe::ShapeRecipe>()?;
                if !shape.bitmaps.0.is_empty()
                    || transform.tz != 0.
                    || transform.perspective_projection.is_some()
                {
                    return None;
                }
                (shape.device_generation, shape.owner).hash(&mut state);
                let m = transform.matrix;
                (
                    [m.a, m.b, m.c, m.d].map(f32::to_bits),
                    m.tx.get(),
                    m.ty.get(),
                )
                    .hash(&mut state);
                let c = transform.color_transform;
                (
                    c.mult_rgba_normalized().map(f32::to_bits),
                    c.r_add,
                    c.g_add,
                    c.b_add,
                    c.a_add,
                )
                    .hash(&mut state);
            }
            Command::PushMask
            | Command::ActivateMask
            | Command::DeactivateMask
            | Command::PopMask => (),
            _ => return None,
        }
    }
    Some(state.finish())
}

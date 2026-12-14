pub mod null;

use crate::bitmap::{
    Bitmap, BitmapBufRead, BitmapFormat, BitmapHandle, BitmapInfo, BitmapSource, PixelRegion,
    RgbaBufRead, SyncHandle,
};
use crate::commands::CommandList;
use crate::error::{Error, RenderFailure, RendererHealth};
use crate::filters::Filter;
use crate::pixel_bender::{PixelBenderShader, PixelBenderShaderHandle};
use crate::pixel_bender_support::PixelBenderShaderArgument;
use crate::quality::StageQuality;
use crate::shape_utils::DistilledShape;
use ruffle_wstr::{FromWStr, WStr};
use std::any::Any;
use std::borrow::Cow;
use std::cell::RefCell;
use std::fmt::Debug;
use std::num::NonZeroU32;
use std::rc::Rc;
use std::sync::Arc;
use swf::{Color, Rectangle, Twips};

pub struct BitmapCacheEntry {
    pub handle: BitmapHandle,
    pub commands: CommandList,
    pub clear: Color,
    pub filters: Vec<Filter>,
}

/// Reclaimable ownership of an optional raster cache. Display-list commands own
/// their handles independently, so eviction only affects later reuse.
pub trait BitmapCacheLease: Debug {
    fn bitmap(&self) -> Option<BitmapInfo>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BitmapUsage {
    Mutable,
    OpaqueMutable,
    Symbol,
    Excluded,
}

/// An optional host correction for a shape's immutable bitmap fill. The
/// selector sees the SWF character id and the encoded symbol's content id.
/// Only matching fills get a private buffer of premultiplied RGBA pixels.
pub type BitmapFillSelector = fn(u16, &[u8; 32]) -> Option<BitmapFillFilter>;
pub type BitmapFillFilter = fn(u32, u32, &mut [[u8; 4]]);

/// Outcome of the stage submission. GPU completion and window presentation occur separately.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FrameOutcome {
    Submitted,
    Deferred,
    NoOutput,
}

/// After display traversal has produced cache draws, the reserved frame must be consumed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FrameSubmission {
    Submitted,
    NoOutput,
}

impl From<FrameSubmission> for FrameOutcome {
    fn from(value: FrameSubmission) -> Self {
        match value {
            FrameSubmission::Submitted => Self::Submitted,
            FrameSubmission::NoOutput => Self::NoOutput,
        }
    }
}

pub trait RenderBackend: Any {
    fn allocator_snapshot(&self) -> Option<ruffle_memory::AllocatorSnapshot> {
        None
    }

    fn memory_device(&self) -> Option<Arc<dyn ruffle_memory::DeviceMemory>> {
        None
    }

    fn set_movie_pipeline_history(&mut self, _data: &[u8], _header: &swf::HeaderExt) {}
    /// Announce immutable JPEG frames without decoding or retaining the movie.
    /// A renderer may use these weak references to predict sequential playback.
    fn define_bitmap_frame(
        &mut self,
        _frame: crate::bitmap::FrameSource,
        _size: crate::bitmap::BitmapSize,
    ) {
    }

    fn decode_bitmap_symbol(
        &mut self,
        source: crate::bitmap::EncodedBitmap<'_>,
        _size: crate::bitmap::BitmapSize,
        _frame: Option<crate::bitmap::FrameSource>,
    ) -> Result<Bitmap<'static>, Error> {
        source.decode()
    }
    fn bitmap_fill_selector(&self) -> Option<BitmapFillSelector> {
        None
    }
    fn display_classifier(&self) -> Option<crate::transform::DisplayClassifier> {
        None
    }

    /// Only reproducible vector draws can be reused across animation loops.
    fn display_raster_key(&self, _commands: &CommandList) -> Option<u64> {
        None
    }

    fn display_sampling_revision(&self) -> u64 {
        0
    }
    fn register_bitmap_with_usage(
        &mut self,
        bitmap: Bitmap<'_>,
        _usage: BitmapUsage,
    ) -> Result<BitmapHandle, Error> {
        self.register_bitmap(bitmap)
    }

    /// Whether solid and nearest-sampled repeated pixels can use compact display geometry.
    fn supports_compact_bitmap(&self, _width: u32, _height: u32) -> bool {
        false
    }

    fn health(&self) -> &RendererHealth;

    fn viewport_dimensions(&self) -> ViewportDimensions;
    // Do not call this method directly - use `player.set_viewport_dimensions`,
    // which will ensure that the stage is properly updated as well.
    fn set_viewport_dimensions(
        &mut self,
        dimensions: ViewportDimensions,
    ) -> Result<(), RenderFailure>;
    fn register_shape(
        &mut self,
        shape: DistilledShape,
        bitmap_source: &dyn BitmapSource,
    ) -> Result<ShapeHandle, RenderFailure>;

    fn register_shape_with_scale(
        &mut self,
        shape: DistilledShape,
        bitmap_source: &dyn BitmapSource,
        _scale: f32,
    ) -> Result<ShapeHandle, RenderFailure> {
        // Default implementation ignores scale
        self.register_shape(shape, bitmap_source)
    }

    /// Register an immutable timeline definition at its first-draw scale.
    fn register_swf_shape(
        &mut self,
        shape: &Rc<swf::Shape>,
        bitmap_source: &dyn BitmapSource,
        scale: f32,
    ) -> Result<ShapeHandle, RenderFailure> {
        self.register_shape_with_scale(shape.as_ref().into(), bitmap_source, scale)
    }

    /// Encode the draw-local filter caches in dependency order before their consumer.
    fn render_offscreen_caches(
        &mut self,
        _entries: Vec<BitmapCacheEntry>,
        _quality: StageQuality,
    ) -> Result<Option<()>, Error> {
        self.health().check()?;
        Ok(None)
    }

    fn render_offscreen(
        &mut self,
        handle: BitmapHandle,
        commands: CommandList,
        quality: StageQuality,
        bounds: PixelRegion,
    ) -> Result<Option<Box<dyn SyncHandle>>, Error>;

    /// Submit pending offscreen draws before an independent encoder can overwrite their inputs.
    fn submit_offscreen_draws(&mut self) -> Result<(), RenderFailure> {
        self.health().check()
    }

    /// Applies the given filter with a `BitmapHandle` source onto a destination `BitmapHandle`.
    /// The `destination_rect` must be calculated by the caller and is assumed to be correct.
    /// Both `source_rect` and `destination_rect` must be valid (`BoundingBox::valid`).
    /// `source` may equal `destination`, in which case a temporary buffer is used internally.
    ///
    /// Returns None if the backend does not support this filter.
    fn apply_filter(
        &mut self,
        _source: BitmapHandle,
        _source_point: (u32, u32),
        _source_size: (u32, u32),
        _destination: BitmapHandle,
        _dest_point: (i32, i32),
        _filter: Filter,
    ) -> Result<Option<Box<dyn SyncHandle>>, Error> {
        Ok(None)
    }

    fn is_filter_supported(&self, _filter: &Filter) -> bool {
        false
    }

    fn is_offscreen_supported(&self) -> bool {
        false
    }

    /// Reserve the output before display traversal mutates bitmap caches. A deferred
    /// frame must be retried with the current display list.
    fn prepare_frame(&mut self) -> Result<bool, RenderFailure> {
        Ok(true)
    }

    /// Release any reserved output if display traversal encounters a terminal error.
    fn discard_frame(&mut self) {}

    fn submit_frame(
        &mut self,
        clear: swf::Color,
        commands: CommandList,
        cache_entries: Vec<BitmapCacheEntry>,
    ) -> Result<FrameOutcome, RenderFailure> {
        if !self.prepare_frame()? {
            return Ok(FrameOutcome::Deferred);
        }
        self.submit_prepared_frame(clear, commands, cache_entries)
            .map(Into::into)
    }

    fn submit_prepared_frame(
        &mut self,
        clear: swf::Color,
        commands: CommandList,
        cache_entries: Vec<BitmapCacheEntry>,
    ) -> Result<FrameSubmission, RenderFailure>;

    fn create_empty_texture(
        &mut self,
        width: NonZeroU32,
        height: NonZeroU32,
    ) -> Result<BitmapHandle, Error>;

    fn register_bitmap(&mut self, bitmap: Bitmap<'_>) -> Result<BitmapHandle, Error>;

    /// Offer an immutable, reconstructible bitmap to the backend's residency
    /// cache. If accepted, the caller may keep only a weak handle and recreate
    /// it after eviction. Never offer mutable BitmapData or GPU-written targets.
    /// Only definitions with a durable CPU source may use an evictable handle.
    fn retain_static_shape(&mut self, handle: ShapeHandle) -> CachedShape {
        CachedShape::Owned(handle)
    }

    fn trim_static_shapes(&mut self) {}

    /// Record movie and content identity only when a backend uses it.
    fn wants_bitmap_symbol_identity(&self) -> bool {
        crate::profile::enabled()
    }

    fn cached_bitmap_symbol(&self, _content: ruffle_memory::ContentId) -> Option<BitmapHandle> {
        None
    }

    fn cache_immutable_bitmap(&mut self, _bitmap: &BitmapHandle) -> bool {
        false
    }

    /// Register a lazily allocated raster target with display-cache ownership.
    fn create_bitmap_cache(
        &mut self,
        width: NonZeroU32,
        height: NonZeroU32,
    ) -> Result<BitmapHandle, Error> {
        self.create_empty_texture(width, height)
    }

    /// None means unmanaged retention. A managed lease may contain no bitmap
    /// after admission fails or the global cache governor evicts it.
    fn retain_bitmap_cache(&mut self, _handle: &BitmapHandle) -> Option<Arc<dyn BitmapCacheLease>> {
        None
    }

    fn update_texture(
        &mut self,
        handle: &BitmapHandle,
        bitmap: Bitmap<'_>,
        region: PixelRegion,
    ) -> Result<(), Error>;

    /// Copies an exact RGBA bitmap region on the GPU when the backend supports it.
    /// Returning `None` keeps the caller on its CPU fallback path.
    fn copy_bitmap_region(
        &mut self,
        _source: BitmapHandle,
        _source_region: PixelRegion,
        _destination: BitmapHandle,
        _destination_region: PixelRegion,
    ) -> Result<Option<Box<dyn SyncHandle>>, Error> {
        Ok(None)
    }

    fn create_context3d(&mut self, profile: Context3DProfile) -> Result<Box<dyn Context3D>, Error>;

    fn debug_info(&self) -> Cow<'static, str>;
    /// An internal name that is used to identify the render-backend.
    fn name(&self) -> &'static str;

    fn set_quality(&mut self, quality: StageQuality) -> Result<(), RenderFailure>;

    /// Sample count used to rasterize the stage and its bitmap caches.
    fn stage_sample_count(&self) -> u32 {
        1
    }

    fn compile_pixelbender_shader(
        &mut self,
        shader: PixelBenderShader,
    ) -> Result<PixelBenderShaderHandle, Error>;

    fn run_pixelbender_shader(
        &mut self,
        handle: PixelBenderShaderHandle,
        arguments: &[PixelBenderShaderArgument],
        target: &PixelBenderTarget,
    ) -> Result<PixelBenderOutput, Error>;

    /// Submit a Pixel Bender job without exposing renderer state to AVM2.
    /// Backends with asynchronous readback override this pair; the default
    /// keeps compatibility for backends that only have a synchronous path.
    fn submit_pixelbender_shader(
        &mut self,
        handle: PixelBenderShaderHandle,
        arguments: &[PixelBenderShaderArgument],
        target: &PixelBenderTarget,
    ) -> Result<PixelBenderPending, Error> {
        self.run_pixelbender_shader(handle, arguments, target)
            .map(PixelBenderPending::ready)
    }

    fn poll_pixelbender_shader(
        &mut self,
        pending: &mut PixelBenderPending,
    ) -> Result<Option<PixelBenderOutput>, Error> {
        Ok(pending.take_ready())
    }

    /// Whether arbitrary current bitmap regions can be read without an earlier
    /// sync token. Chained copies require this capability to cover older writes.
    fn supports_bitmap_region_readback(&self) -> bool {
        false
    }

    fn supports_bitmap_grid(&self) -> bool {
        false
    }

    /// Gather premultiplied RGBA texels in grid order. Return None if the
    /// optional storage is unavailable; the caller can still read one pixel.
    fn read_bitmap_grid(
        &mut self,
        _handle: &BitmapHandle,
        _grid: crate::bitmap::PixelGrid,
    ) -> Result<Option<Vec<u8>>, RenderFailure> {
        Ok(None)
    }

    /// Read the current GPU pixels in exactly this region, without consuming a
    /// previously issued sync token. Unsupported backends return Ok(None) and
    /// do not call the callback; failures must propagate as errors.
    fn read_bitmap_region(
        &mut self,
        _handle: &BitmapHandle,
        _region: PixelRegion,
        _with_rgba: RgbaBufRead,
    ) -> Result<Option<()>, Error> {
        Ok(None)
    }

    /// Backends with a native BGRA transfer path can deliver its bytes directly.
    fn read_bitmap_region_native(
        &mut self,
        handle: &BitmapHandle,
        region: PixelRegion,
        read: BitmapBufRead,
    ) -> Result<Option<()>, Error> {
        self.read_bitmap_region(
            handle,
            region,
            Box::new(|bytes, stride| read(bytes, stride, BitmapFormat::Rgba)),
        )
    }

    /// Read disjoint regions of one live bitmap version. Each callback starts
    /// at the first pixel of its region. Other CPU-owned pixels stay untouched.
    fn read_bitmap_regions_native(
        &mut self,
        handle: &BitmapHandle,
        _bounds: PixelRegion,
        regions: &[PixelRegion],
        visit: crate::bitmap::BitmapRegionRead<'_>,
    ) -> Result<Option<()>, Error> {
        for &region in regions {
            let mut result = None;
            let available = self.read_bitmap_region_native(
                handle,
                region,
                Box::new(|bytes, stride, format| {
                    result = Some(visit(region, bytes, stride, format));
                }),
            )?;
            if available.is_none() {
                return Ok(None);
            }
            result.ok_or_else(|| {
                RenderFailure::new(
                    crate::error::RenderFailureKind::MapFailed,
                    "bitmap readback returned no pixels",
                )
            })??;
        }
        Ok(Some(()))
    }

    fn resolve_sync_handle_native(
        &mut self,
        handle: Box<dyn SyncHandle>,
        read: BitmapBufRead,
    ) -> Result<(), Error> {
        self.resolve_sync_handle(
            handle,
            Box::new(|bytes, stride| read(bytes, stride, BitmapFormat::Rgba)),
        )
    }

    fn resolve_sync_handle(
        &mut self,
        handle: Box<dyn SyncHandle>,
        with_rgba: RgbaBufRead,
    ) -> Result<(), Error>;
}

pub enum PixelBenderTarget {
    // The shader will write to the provided bitmap texture,
    // producing a `PixelBenderOutput::Bitmap` with the corresponding
    // `SyncHandle`
    Bitmap(BitmapHandle),
    // The shader will write to a temporary texture, which will then
    // be immediately read back as bytes (in `PixelBenderOutput::Bytes`)
    Bytes { width: u32, height: u32 },
}

pub enum PixelBenderOutput {
    Bitmap(Box<dyn SyncHandle>),
    Bytes(Vec<u8>),
}

/// Opaque state owned by a renderer between submission and readback.
/// No AVM value or renderer reference is stored here.
pub struct PixelBenderPending {
    backend: Box<dyn Any>,
    ready: Option<PixelBenderOutput>,
}

impl PixelBenderPending {
    pub fn ready(output: PixelBenderOutput) -> Self {
        Self {
            backend: Box::new(()),
            ready: Some(output),
        }
    }

    pub fn from_backend<T: Any>(state: T) -> Self {
        Self {
            backend: Box::new(state),
            ready: None,
        }
    }

    pub fn backend_mut<T: Any>(&mut self) -> Option<&mut T> {
        self.backend.downcast_mut::<T>()
    }

    fn take_ready(&mut self) -> Option<PixelBenderOutput> {
        self.ready.take()
    }
}

pub trait IndexBuffer: Any {}
pub trait VertexBuffer: Any {}

pub trait ShaderModule: Any {}

pub trait Texture: Any + Debug {
    fn width(&self) -> u32;
    fn height(&self) -> u32;
}

pub trait RawTexture: Any + Debug {
    fn equals(&self, other: &dyn RawTexture) -> bool;
}

#[cfg(feature = "wgpu")]
impl RawTexture for wgpu::Texture {
    fn equals(&self, other: &dyn RawTexture) -> bool {
        if let Some(other_texture) = (other as &dyn Any).downcast_ref::<wgpu::Texture>() {
            std::ptr::eq(self, other_texture)
        } else {
            false
        }
    }
}

#[derive(Debug, Copy, Clone)]
pub enum Context3DTextureFormat {
    Bgra,
    BgraPacked,
    BgrPacked,
    Compressed,
    CompressedAlpha,
    RgbaHalfFloat,
}

impl FromWStr for Context3DTextureFormat {
    type Err = ();

    fn from_wstr(s: &WStr) -> Result<Self, Self::Err> {
        if s == b"bgra" {
            Ok(Context3DTextureFormat::Bgra)
        } else if s == b"bgraPacked4444" {
            Ok(Context3DTextureFormat::BgraPacked)
        } else if s == b"bgrPacked565" {
            Ok(Context3DTextureFormat::BgrPacked)
        } else if s == b"compressed" {
            Ok(Context3DTextureFormat::Compressed)
        } else if s == b"compressedAlpha" {
            Ok(Context3DTextureFormat::CompressedAlpha)
        } else if s == b"rgbaHalfFloat" {
            Ok(Context3DTextureFormat::RgbaHalfFloat)
        } else {
            Err(())
        }
    }
}

#[derive(Debug, Copy, Clone)]
pub enum Context3DBlendFactor {
    DestinationAlpha,
    DestinationColor,
    One,
    OneMinusDestinationAlpha,
    OneMinusDestinationColor,
    OneMinusSourceAlpha,
    OneMinusSourceColor,
    SourceAlpha,
    SourceColor,
    Zero,
}

impl FromWStr for Context3DBlendFactor {
    type Err = ();

    fn from_wstr(s: &WStr) -> Result<Self, Self::Err> {
        if s == b"destinationAlpha" {
            Ok(Context3DBlendFactor::DestinationAlpha)
        } else if s == b"destinationColor" {
            Ok(Context3DBlendFactor::DestinationColor)
        } else if s == b"one" {
            Ok(Context3DBlendFactor::One)
        } else if s == b"oneMinusDestinationAlpha" {
            Ok(Context3DBlendFactor::OneMinusDestinationAlpha)
        } else if s == b"oneMinusDestinationColor" {
            Ok(Context3DBlendFactor::OneMinusDestinationColor)
        } else if s == b"oneMinusSourceAlpha" {
            Ok(Context3DBlendFactor::OneMinusSourceAlpha)
        } else if s == b"oneMinusSourceColor" {
            Ok(Context3DBlendFactor::OneMinusSourceColor)
        } else if s == b"sourceAlpha" {
            Ok(Context3DBlendFactor::SourceAlpha)
        } else if s == b"sourceColor" {
            Ok(Context3DBlendFactor::SourceColor)
        } else if s == b"zero" {
            Ok(Context3DBlendFactor::Zero)
        } else {
            Err(())
        }
    }
}

pub enum BufferUsage {
    DynamicDraw,
    StaticDraw,
}

pub enum ProgramType {
    Vertex,
    Fragment,
}

impl FromWStr for ProgramType {
    type Err = ();

    fn from_wstr(s: &WStr) -> Result<Self, Self::Err> {
        if s == b"vertex" {
            Ok(ProgramType::Vertex)
        } else if s == b"fragment" {
            Ok(ProgramType::Fragment)
        } else {
            Err(())
        }
    }
}

pub trait Context3D: Any {
    fn health(&self) -> &crate::error::RendererHealth;
    fn profile(&self) -> Context3DProfile;
    // The BitmapHandle for the texture we're rendering to
    fn bitmap_handle(&self) -> BitmapHandle;
    // The BitmapHandle for the current back buffer texture, or `None` if the back
    // buffer hasn't been configured yet. Unlike `bitmap_handle` (which is the front
    // buffer, shown after `present`), this holds the content rendered since the
    // last `present`.
    fn back_buffer_handle(&self) -> Option<BitmapHandle>;
    // The (width, height) of the back buffer, or `None` before it is configured.
    fn back_buffer_size(&self) -> Option<(u32, u32)>;
    // Whether every buffer has been cleared since the last `present` (or since
    // the context was created). Flash requires a clear each frame before
    // drawing, so `Context3D.drawToBitmapData` throws Error #3692 when false.
    fn buffers_cleared(&self) -> bool;
    // Whether or not we should actually render the texture
    // as part of stage rendering
    fn should_render(&self) -> bool;

    // Get a 'disposed' handle - this is what we store in all IndexBuffer3D
    // objects after dispose() has been called.
    fn disposed_index_buffer_handle(&self) -> Rc<dyn IndexBuffer>;

    // Get a 'disposed' handle - this is what we store in all VertexBuffer3D
    // objects after dispose() has been called.
    fn disposed_vertex_buffer_handle(&self) -> Rc<dyn VertexBuffer>;

    fn create_index_buffer(
        &mut self,
        usage: BufferUsage,
        num_indices: u32,
    ) -> Result<Box<dyn IndexBuffer>, crate::error::RenderFailure>;
    fn create_vertex_buffer(
        &mut self,
        usage: BufferUsage,
        num_vertices: u32,
        data_32_per_vertex: u8,
    ) -> Result<Rc<dyn VertexBuffer>, crate::error::RenderFailure>;

    fn create_texture(
        &mut self,
        width: u32,
        height: u32,
        format: Context3DTextureFormat,
        optimize_for_render_to_texture: bool,
        streaming_levels: u32,
    ) -> Result<Rc<dyn Texture>, Error>;
    fn create_cube_texture(
        &mut self,
        size: u32,
        format: Context3DTextureFormat,
        optimize_for_render_to_texture: bool,
        streaming_levels: u32,
    ) -> Result<Rc<dyn Texture>, Error>;

    fn upload_shaders(
        &mut self,
        module: &RefCell<Option<Rc<dyn ShaderModule>>>,
        vertex_shader_agal: Vec<u8>,
        fragment_shader_agal: Vec<u8>,
    ) -> Result<(), naga_agal::AgalError>;

    fn process_command(
        &mut self,
        command: Context3DCommand<'_>,
    ) -> Result<(), crate::error::RenderFailure>;

    fn present(&mut self);
}

#[derive(Copy, Clone, Debug)]
pub enum Context3DVertexBufferFormat {
    Float1,
    Float2,
    Float3,
    Float4,
    Bytes4,
}

impl FromWStr for Context3DVertexBufferFormat {
    type Err = ();

    fn from_wstr(s: &WStr) -> Result<Self, Self::Err> {
        if s == b"float1" {
            Ok(Context3DVertexBufferFormat::Float1)
        } else if s == b"float2" {
            Ok(Context3DVertexBufferFormat::Float2)
        } else if s == b"float3" {
            Ok(Context3DVertexBufferFormat::Float3)
        } else if s == b"float4" {
            Ok(Context3DVertexBufferFormat::Float4)
        } else if s == b"bytes4" {
            Ok(Context3DVertexBufferFormat::Bytes4)
        } else {
            Err(())
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub enum Context3DTriangleFace {
    None,
    Back,
    Front,
    FrontAndBack,
}

impl FromWStr for Context3DTriangleFace {
    type Err = ();

    fn from_wstr(s: &WStr) -> Result<Self, Self::Err> {
        if s == b"none" {
            Ok(Context3DTriangleFace::None)
        } else if s == b"back" {
            Ok(Context3DTriangleFace::Back)
        } else if s == b"front" {
            Ok(Context3DTriangleFace::Front)
        } else if s == b"frontAndBack" {
            Ok(Context3DTriangleFace::FrontAndBack)
        } else {
            Err(())
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub enum Context3DProfile {
    Baseline,
    BaselineConstrained,
    BaselineExtended,
    Standard,
    StandardConstrained,
    StandardExtended,
}

#[derive(Copy, Clone, Debug)]
pub enum Context3DCompareMode {
    Never,
    Less,
    Equal,
    LessEqual,
    Greater,
    NotEqual,
    GreaterEqual,
    Always,
}

impl FromWStr for Context3DCompareMode {
    type Err = ();

    fn from_wstr(s: &WStr) -> Result<Self, Self::Err> {
        if s == b"never" {
            Ok(Context3DCompareMode::Never)
        } else if s == b"less" {
            Ok(Context3DCompareMode::Less)
        } else if s == b"equal" {
            Ok(Context3DCompareMode::Equal)
        } else if s == b"lessEqual" {
            Ok(Context3DCompareMode::LessEqual)
        } else if s == b"greater" {
            Ok(Context3DCompareMode::Greater)
        } else if s == b"notEqual" {
            Ok(Context3DCompareMode::NotEqual)
        } else if s == b"greaterEqual" {
            Ok(Context3DCompareMode::GreaterEqual)
        } else if s == b"always" {
            Ok(Context3DCompareMode::Always)
        } else {
            Err(())
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub enum Context3DStencilAction {
    DecrementSaturate,
    DecrementWrap,
    IncrementSaturate,
    IncrementWrap,
    Invert,
    Keep,
    Set,
    Zero,
}

impl FromWStr for Context3DStencilAction {
    type Err = ();

    fn from_wstr(s: &WStr) -> Result<Self, Self::Err> {
        if s == b"decrementSaturate" {
            Ok(Context3DStencilAction::DecrementSaturate)
        } else if s == b"decrementWrap" {
            Ok(Context3DStencilAction::DecrementWrap)
        } else if s == b"incrementSaturate" {
            Ok(Context3DStencilAction::IncrementSaturate)
        } else if s == b"incrementWrap" {
            Ok(Context3DStencilAction::IncrementWrap)
        } else if s == b"invert" {
            Ok(Context3DStencilAction::Invert)
        } else if s == b"keep" {
            Ok(Context3DStencilAction::Keep)
        } else if s == b"set" {
            Ok(Context3DStencilAction::Set)
        } else if s == b"zero" {
            Ok(Context3DStencilAction::Zero)
        } else {
            Err(())
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub enum Context3DWrapMode {
    Clamp,
    ClampURepeatV,
    Repeat,
    RepeatUClampV,
}

impl FromWStr for Context3DWrapMode {
    type Err = ();

    fn from_wstr(s: &WStr) -> Result<Self, Self::Err> {
        if s == b"clamp" {
            Ok(Context3DWrapMode::Clamp)
        } else if s == b"clamp_u_repeat_v" {
            Ok(Context3DWrapMode::ClampURepeatV)
        } else if s == b"repeat" {
            Ok(Context3DWrapMode::Repeat)
        } else if s == b"repeat_u_clamp_v" {
            Ok(Context3DWrapMode::RepeatUClampV)
        } else {
            Err(())
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub enum Context3DTextureFilter {
    Anisotropic16X,
    Anisotropic2X,
    Anisotropic4X,
    Anisotropic8X,
    Linear,
    Nearest,
}

impl FromWStr for Context3DTextureFilter {
    type Err = ();

    fn from_wstr(s: &WStr) -> Result<Self, Self::Err> {
        if s == b"anisotropic16x" {
            Ok(Context3DTextureFilter::Anisotropic16X)
        } else if s == b"anisotropic2x" {
            Ok(Context3DTextureFilter::Anisotropic2X)
        } else if s == b"anisotropic4x" {
            Ok(Context3DTextureFilter::Anisotropic4X)
        } else if s == b"anisotropic8x" {
            Ok(Context3DTextureFilter::Anisotropic8X)
        } else if s == b"linear" {
            Ok(Context3DTextureFilter::Linear)
        } else if s == b"nearest" {
            Ok(Context3DTextureFilter::Nearest)
        } else {
            Err(())
        }
    }
}
pub enum Context3DCommand<'a> {
    Clear {
        red: f64,
        green: f64,
        blue: f64,
        alpha: f64,
        depth: f64,
        stencil: u32,
        mask: u32,
    },
    ConfigureBackBuffer {
        width: u32,
        height: u32,
        anti_alias: u32,
        depth_and_stencil: bool,
        wants_best_resolution: bool,
        wants_best_resolution_on_browser_zoom: bool,
    },
    SetRenderToTexture {
        texture: Rc<dyn Texture>,
        enable_depth_and_stencil: bool,
        anti_alias: u32,
        surface_selector: u32,
    },
    SetRenderToBackBuffer,

    UploadToIndexBuffer {
        buffer: &'a mut dyn IndexBuffer,
        start_offset: usize,
        data: &'a [u8],
    },

    UploadToVertexBuffer {
        buffer: Rc<dyn VertexBuffer>,
        start_vertex: usize,
        data32_per_vertex: u8,
        data: &'a [u8],
    },

    DrawTriangles {
        index_buffer: &'a dyn IndexBuffer,
        first_index: usize,
        num_triangles: isize,
    },

    SetVertexBufferAt {
        index: u32,
        buffer: Option<(Rc<dyn VertexBuffer>, Context3DVertexBufferFormat)>,
        buffer_offset: u32,
    },

    SetShaders {
        module: Option<Rc<dyn ShaderModule>>,
    },
    SetProgramConstants {
        program_type: ProgramType,
        first_register: u32,
        matrix_raw_data_column_major: &'a [[u8; 4]],
    },
    SetCulling {
        face: Context3DTriangleFace,
    },
    CopyBitmapToTexture {
        source: &'a [u8],
        /// BitmapData stores BGRA pixels. Encoded texture payloads already use the destination layout.
        source_is_bgra: bool,
        source_width: u32,
        source_height: u32,
        dest: Rc<dyn Texture>,
        layer: u32,
    },
    SetTextureAt {
        sampler: u32,
        texture: Option<Rc<dyn Texture>>,
        cube: bool,
    },
    SetColorMask {
        red: bool,
        green: bool,
        blue: bool,
        alpha: bool,
    },
    SetDepthTest {
        depth_mask: bool,
        pass_compare_mode: Context3DCompareMode,
    },
    SetBlendFactors {
        source_factor: Context3DBlendFactor,
        destination_factor: Context3DBlendFactor,
    },
    SetSamplerStateAt {
        sampler: u32,
        wrap: Context3DWrapMode,
        filter: Context3DTextureFilter,
    },
    SetScissorRectangle {
        rect: Option<Rectangle<Twips>>,
    },
    SetStencilActions {
        triangle_face: Context3DTriangleFace,
        compare_mode: Context3DCompareMode,
        on_both_pass: Context3DStencilAction,
        on_depth_fail: Context3DStencilAction,
        on_depth_pass_stencil_fail: Context3DStencilAction,
    },
    SetStencilReferenceValue {
        reference_value: u32,
        read_mask: u32,
        write_mask: u32,
    },
}

#[derive(Clone, Debug)]
pub struct ShapeHandle(pub Arc<dyn ShapeHandleImpl>);

#[derive(Clone, Debug)]
pub enum CachedShape {
    Owned(ShapeHandle),
    Managed(std::rc::Rc<dyn ShapeResidency>),
}
impl CachedShape {
    pub fn get(&self) -> Option<ShapeHandle> {
        match self {
            Self::Owned(handle) => Some(handle.clone()),
            Self::Managed(lease) => lease.get(),
        }
    }
}

pub trait ShapeResidency: Debug {
    fn get(&self) -> Option<ShapeHandle>;
}

pub trait ShapeHandleImpl: Any + Debug {
    /// Conservative bytes pinned by a retained command. None forbids retention
    /// (e.g. mutable bitmap fills whose external storage is not accounted).
    fn retained_bytes(&self) -> Option<usize> {
        None
    }
    /// Local pixel bounds of all rasterized geometry, including strokes.
    fn bounds(&self) -> Option<[f64; 4]> {
        None
    }
}

#[derive(Copy, Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct ViewportDimensions {
    /// The dimensions of the stage's containing viewport.
    pub width: u32,
    pub height: u32,

    /// The scale factor of the containing viewport from standard-size pixels
    /// to device-scale pixels.
    pub scale_factor: f64,
}

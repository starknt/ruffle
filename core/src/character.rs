use std::cell::OnceCell;

use crate::backend::audio::SoundHandle;
use crate::binary_data::BinaryData;
use crate::display_object::{
    Avm1Button, Avm2Button, BitmapClass, EditText, Graphic, MorphShape, MovieClip, Text, Video,
};
use crate::font::Font;
use gc_arena::barrier::unlock;
use gc_arena::lock::Lock;
use gc_arena::{Collect, Gc, Mutation};
use ruffle_common::tag_utils::{BitmapPayload, SwfMovieData};
use ruffle_render::backend::RenderBackend;
use ruffle_render::bitmap::{Bitmap as RenderBitmap, BitmapHandle, BitmapSize};
use ruffle_render::error::Error as RenderError;
use swf::DefineBitsLossless;

#[derive(Copy, Clone, Collect, Debug)]
#[collect(no_drop)]
pub enum Character<'gc> {
    EditText(EditText<'gc>),
    Graphic(Graphic<'gc>),
    MovieClip(MovieClip<'gc>),
    Bitmap(Gc<'gc, BitmapCharacter<'gc>>),
    Avm1Button(Avm1Button<'gc>),
    Avm2Button(Avm2Button<'gc>),
    Font(Font<'gc>),
    MorphShape(MorphShape<'gc>),
    Text(Text<'gc>),
    Sound(Gc<'gc, SoundHandle>),
    Video(Video<'gc>),
    BinaryData(Gc<'gc, BinaryData>),
}

#[derive(Collect, Debug)]
#[collect(no_drop)]
pub struct BitmapCharacter<'gc> {
    #[collect(require_static)]
    compressed: std::rc::Rc<crate::bitmap::symbol_pixels::SymbolImage>,
    /// A lazily constructed GPU handle, used when performing fills with this bitmap
    #[collect(require_static)]
    handle: OnceCell<BitmapHandle>,
    /// The bitmap class set by `SymbolClass` - this is used when we instantaite
    /// a `Bitmap` displayobject.
    avm2_class: Lock<BitmapClass<'gc>>,
}

impl<'gc> BitmapCharacter<'gc> {
    pub fn new(symbol: ruffle_memory::SymbolId, compressed: CompressedBitmap) -> Self {
        Self {
            compressed: std::rc::Rc::new(crate::bitmap::symbol_pixels::SymbolImage::new(
                Some(symbol),
                compressed,
            )),
            handle: OnceCell::default(),
            avm2_class: Lock::new(BitmapClass::NoSubclass),
        }
    }

    pub fn compressed(&self) -> &CompressedBitmap {
        &self.compressed.data
    }

    pub(crate) fn symbol_image(&self) -> std::rc::Rc<crate::bitmap::symbol_pixels::SymbolImage> {
        self.compressed.clone()
    }

    pub fn avm2_class(&self) -> BitmapClass<'gc> {
        self.avm2_class.get()
    }

    pub fn set_avm2_class(this: Gc<'gc, Self>, bitmap_class: BitmapClass<'gc>, mc: &Mutation<'gc>) {
        unlock!(Gc::write(mc, this), Self, avm2_class).set(bitmap_class);
    }

    pub fn bitmap_handle(
        &self,
        backend: &mut dyn RenderBackend,
    ) -> Result<BitmapHandle, RenderError> {
        // FIXME - use `OnceCell::get_or_try_init` when stabilized.
        if let Some(handle) = self.handle.get() {
            return Ok(handle.clone());
        }
        if let Some(fill) = self.compressed.filtered_fill(backend)? {
            let _ = self.handle.set(fill.clone());
            return Ok(fill);
        }
        let new_handle = self.compressed.view(backend)?;
        if !backend.cache_immutable_bitmap(&new_handle) {
            let _ = self.handle.set(new_handle.clone());
        }
        Ok(new_handle)
    }
}

/// Holds a bitmap from an SWF tag, plus the decoded width/height.
/// We avoid decompressing the image until it's actually needed - some pathological SWFS
/// like 'House' have thousands of highly-compressed (mostly empty) bitmaps, which can
/// take over 10GB of ram if we decompress them all during preloading.
#[derive(Clone, Debug)]
pub enum CompressedBitmap {
    Jpeg {
        data: BitmapPayload,
        alpha: Option<BitmapPayload>,
        width: u32,
        height: u32,
    },
    Lossless {
        version: u8,
        id: u16,
        format: swf::BitmapFormat,
        width: u16,
        height: u16,
        data: BitmapPayload,
    },
}

impl CompressedBitmap {
    pub(crate) fn lossless(movie: &SwfMovieData, tag: DefineBitsLossless<'_>) -> Self {
        Self::Lossless {
            version: tag.version,
            id: tag.id,
            format: tag.format,
            width: tag.width,
            height: tag.height,
            data: movie.bitmap_payload(tag.data),
        }
    }

    pub(crate) fn shared_key(&self) -> ruffle_memory::ContentId {
        use ruffle_memory::ContentId;
        match self {
            Self::Jpeg {
                data,
                alpha,
                width,
                height,
            } => ContentId::from_parts(&[
                b"jpeg",
                &width.to_le_bytes(),
                &height.to_le_bytes(),
                &[u8::from(alpha.is_some())],
                data,
                alpha.as_deref().unwrap_or_default(),
            ]),
            Self::Lossless {
                version,
                format,
                width,
                height,
                data,
                ..
            } => {
                let format = match *format {
                    swf::BitmapFormat::ColorMap8 { num_colors } => [3, num_colors],
                    swf::BitmapFormat::Rgb15 => [4, 0],
                    swf::BitmapFormat::Rgb32 => [5, 0],
                };
                ContentId::from_parts(&[
                    b"lossless",
                    &[*version],
                    &format,
                    &width.to_le_bytes(),
                    &height.to_le_bytes(),
                    data,
                ])
            }
        }
    }

    pub(crate) fn capacity(&self) -> usize {
        match self {
            Self::Jpeg { data, alpha, .. } => {
                data.heap_capacity() + alpha.as_ref().map_or(0, BitmapPayload::heap_capacity)
            }
            Self::Lossless { data, .. } => data.heap_capacity(),
        }
    }

    pub fn size(&self) -> BitmapSize {
        match self {
            CompressedBitmap::Jpeg { width, height, .. } => BitmapSize {
                width: *width,
                height: *height,
            },
            Self::Lossless { width, height, .. } => BitmapSize {
                width: (*width).into(),
                height: (*height).into(),
            },
        }
    }

    // The decoder borrows the tag only for this call. Its compressed bytes can
    // therefore live in either a heap allocation or a read-only mmap.
    pub(crate) fn with_encoded<R>(
        &self,
        f: impl FnOnce(ruffle_render::bitmap::EncodedBitmap<'_>) -> R,
    ) -> R {
        use ruffle_render::bitmap::EncodedBitmap;
        match self {
            Self::Jpeg { data, alpha, .. } => f(EncodedBitmap::Jpeg {
                data,
                alpha: alpha.as_deref(),
            }),
            Self::Lossless {
                version,
                id,
                format,
                width,
                height,
                data,
            } => f(EncodedBitmap::Lossless(&DefineBitsLossless {
                version: *version,
                id: *id,
                format: *format,
                width: *width,
                height: *height,
                data: std::borrow::Cow::Borrowed(data),
            })),
        }
    }
    pub fn decode(&self) -> Result<RenderBitmap<'static>, RenderError> {
        self.with_encoded(|source| source.decode())
    }
}

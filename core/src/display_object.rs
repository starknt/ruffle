use crate::avm1::{
    ActivationIdentifier as Avm1ActivationIdentifier, Object as Avm1Object, Value as Avm1Value,
};
use crate::avm2::{
    Activation as Avm2Activation, Avm2, Error as Avm2Error, LoaderInfoObject,
    Multiname as Avm2Multiname, Object as Avm2Object, StageObject as Avm2StageObject, TObject as _,
    Value as Avm2Value,
};
use crate::context::{RenderContext, UpdateContext};
use crate::drawing::Drawing;
use crate::prelude::*;
use crate::string::{AvmString, WString};
use crate::tag_utils::SwfMovie;
use crate::types::{Degrees, Percent};
use crate::vminterface::Instantiator;
use bitflags::bitflags;
use gc_arena::barrier::{Write, unlock};
use gc_arena::lock::Lock;
use gc_arena::{Collect, Gc, Mutation};
use ruffle_macros::{enum_trait_object, istr};
use ruffle_render::perspective_projection::PerspectiveProjection;
use ruffle_render::pixel_bender::PixelBenderShaderHandle;
use ruffle_render::transform::{Transform, TransformStack};
use std::cell::{Cell, OnceCell, Ref, RefCell, RefMut};
pub(crate) mod snapshot;
#[cfg(test)]
mod snapshot_tests;
use std::fmt::Debug;
use std::hash::Hash;
use std::num::NonZero;
use swf::{ColorTransform, Fixed8};

// Used only to reject a clean-subtree result when an AS callback mutated the
// tree during construction. Thread-local because all display/AVM work stays on
// the player thread; unrelated players can only cause conservative invalidation.
thread_local! {
    static CONSTRUCTION_REVISION: Cell<u64> = const { Cell::new(0) };
}

fn construction_revision() -> u64 {
    CONSTRUCTION_REVISION.get()
}

// Hidden button states have no parent link to their button. A separate epoch
// invalidates proofs that include buttons without retaining foreign GC roots.
thread_local! {
    static BUTTON_STATE_REVISION: Cell<u64> = const { Cell::new(0) };
}

pub(crate) fn button_state_revision() -> u64 {
    BUTTON_STATE_REVISION.get()
}

mod avm1_button;
mod avm2_button;
mod bitmap;
mod container;
mod edit_text;
#[cfg(test)]
mod geometry_tests;
mod graphic;
mod interactive;
mod loader_display;
mod morph_shape;
mod movie_clip;
mod stage;
mod text;
mod text_line;
mod video;

use crate::avm1::Activation;
use crate::display_object::bitmap::BitmapWeak;
pub use crate::display_object::container::{
    DisplayObjectContainer, TDisplayObjectContainer, dispatch_added_event_only,
    dispatch_added_to_stage_event_only,
};
pub use avm1_button::{Avm1Button, ButtonState, ButtonTracking};
pub use avm2_button::Avm2Button;
pub use bitmap::{Bitmap, BitmapClass};
#[allow(unused)]
pub use edit_text::LayoutDebugBoxesFlag;
pub use edit_text::{AutoSizeMode, EditText, TextSelection};
pub use graphic::Graphic;
pub use interactive::{Avm2MousePick, InteractiveObject, TInteractiveObject};
pub use loader_display::LoaderDisplay;
pub use morph_shape::MorphShape;
pub use movie_clip::{GotoInfo, MovieClip, MovieClipHandle, MovieClipWeak, Scene, StopOrPlay};
use ruffle_render::backend::{BitmapCacheEntry, RenderBackend};
use ruffle_render::bitmap::{BitmapInfo, PixelSnapping};
use ruffle_render::blend::ExtendedBlendMode;
use ruffle_render::commands::{CommandHandler, CommandList, RenderBlendMode};
use ruffle_render::filters::Filter;
pub use stage::{Stage, StageAlign, StageDisplayState, StageScaleMode};
pub use text::{Text, TextSnapshot};
pub use text_line::TextLine;
pub use video::Video;

use self::loader_display::LoaderDisplayWeak;

/// A host texture publication changes only rasters which sampled a target.
/// Unclassified rasters must be inspected once when the host enables sampling.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
enum CachedSampling {
    #[default]
    Disabled,
    Independent,
    Target(u64),
}

impl CachedSampling {
    fn invalidated(self, revision: Option<u64>) -> bool {
        match self {
            Self::Disabled => revision.is_some(),
            Self::Independent => false,
            Self::Target(old) => Some(old) != revision,
        }
    }
}

/// If a `DisplayObject` is marked `cacheAsBitmap` (via tag or AS),
/// this struct keeps the information required to uphold that cache.
/// A cached Display Object must have its bitmap invalidated when
/// any "visual" change happens, which can include:
/// - Changing the rotation
/// - Changing the scale
/// - Changing the alpha
/// - Changing the color transform
/// - Any "visual" change to children, **including** position changes
///
/// Position changes to the cached Display Object does not regenerate the cache,
/// allowing Display Objects to move freely without being regenerated.
///
/// Flash isn't very good at always recognising when it should be invalidated,
/// and there's cases such as changing the blend mode which don't always trigger it.
///
#[derive(Debug, Default)]
pub struct BitmapCache {
    sampling: CachedSampling,
    /// The `Matrix.a` value that was last used with this cache
    matrix_a: f32,
    /// The `Matrix.b` value that was last used with this cache
    matrix_b: f32,
    /// The `Matrix.c` value that was last used with this cache
    matrix_c: f32,
    /// The `Matrix.d` value that was last used with this cache
    matrix_d: f32,

    sample_count: u32,

    /// The width of the original bitmap, pre-filters
    source_width: u32,

    /// The height of the original bitmap, pre-filters
    source_height: u32,

    /// The offset used to draw the final bitmap (i.e. if a filter increases the size)
    draw_offset: Point<i32>,

    /// The current contents of the cache, if any. Values are post-filters.
    bitmap: Option<BitmapInfo>,

    retained: Option<std::sync::Arc<dyn ruffle_render::backend::BitmapCacheLease>>,
    transient: Option<(
        u64,
        u32,
        u32,
        std::sync::Weak<dyn ruffle_render::bitmap::BitmapHandleImpl>,
    )>,
    retention: AdaptiveBitmapCache,
    filter_space: Option<(u64, [f32; 2])>,
    quality: Option<ruffle_render::quality::StageQuality>,
}

// Instantiation clones display state, never another object's writable raster.
impl Clone for BitmapCache {
    fn clone(&self) -> Self {
        Self::default()
    }
}

/// Retention changes storage lifetime only. Every visible frame still uses the
/// same cache rasterization, filters, color transform and pixel snapping.
#[derive(Clone, Debug)]
struct AdaptiveBitmapCache {
    frame: Option<u64>,
    dirty_frames: u8,
    stable_frames: u8,
    retain: bool,
}
impl Default for AdaptiveBitmapCache {
    fn default() -> Self {
        Self {
            frame: None,
            dirty_frames: 0,
            stable_frames: 0,
            retain: true,
        }
    }
}
impl AdaptiveBitmapCache {
    fn observe(&mut self, frame: u64, changed: bool) {
        if self.frame == Some(frame) {
            return;
        }
        self.frame = Some(frame);
        if changed {
            self.stable_frames = 0;
            self.dirty_frames = self.dirty_frames.saturating_add(1);
            if self.dirty_frames >= 8 {
                self.retain = false;
            }
        } else {
            self.dirty_frames = 0;
            self.stable_frames = self.stable_frames.saturating_add(1);
            if self.stable_frames >= 30 {
                self.retain = true;
            }
        }
    }
}

impl BitmapCache {
    /// Forcefully make this BitmapCache invalid and require regeneration.
    /// This should be used for changes that aren't automatically detected, such as children.
    pub fn make_dirty(&mut self) {
        // Setting the old transform to something invalid is a cheap way of making it invalid,
        // without reserving an extra field for.
        self.matrix_a = f32::NAN;
    }

    fn content_changed(&self, other: &Matrix, source_width: u32, source_height: u32) -> bool {
        self.matrix_a != other.a
            || self.matrix_b != other.b
            || self.matrix_c != other.c
            || self.matrix_d != other.d
            || self.source_width != source_width
            || self.source_height != source_height
    }

    /// Clears any dirtiness and ensure there's an appropriately sized texture allocated
    #[expect(clippy::too_many_arguments)]
    fn update(
        &mut self,
        renderer: &mut dyn RenderBackend,
        matrix: Matrix,
        source_width: u32,
        source_height: u32,
        actual_width: u32,
        actual_height: u32,
        draw_offset: Point<i32>,
        _swf_version: u8,
    ) {
        self.sample_count = renderer.stage_sample_count();
        self.matrix_a = matrix.a;
        self.matrix_b = matrix.b;
        self.matrix_c = matrix.c;
        self.matrix_d = matrix.d;
        self.source_width = source_width;
        self.source_height = source_height;
        self.draw_offset = draw_offset;
        let had_lease = self.retained.is_some();
        self.bitmap = self.bitmap();
        self.retained = None;
        if self
            .bitmap
            .as_ref()
            .is_some_and(|current| current.width == actual_width && current.height == actual_height)
        {
            return;
        }
        if renderer.is_offscreen_supported()
            && let Some(actual_width) = NonZero::new(actual_width)
            && let Some(actual_height) = NonZero::new(actual_height)
        {
            let handle = renderer.create_bitmap_cache(actual_width, actual_height);
            self.bitmap = match handle {
                Ok(handle) => {
                    let (width, height) = (actual_width.get(), actual_height.get());
                    ruffle_render::profile::work(|work| {
                        if self.bitmap.is_some() {
                            work.cache_target_resized += 1;
                        } else if had_lease {
                            work.cache_target_lease_unavailable += 1;
                        } else if let Some((_, old_width, old_height, old)) = &self.transient {
                            if (width, height) != (*old_width, *old_height) {
                                work.cache_target_resized += 1;
                            } else if old.strong_count() == 0 {
                                work.cache_target_expired += 1;
                            } else {
                                work.cache_target_still_live += 1;
                            }
                        } else {
                            work.cache_target_fresh += 1;
                        }
                    });
                    Some(BitmapInfo {
                        width,
                        height,
                        handle,
                    })
                }
                Err(error) => {
                    renderer.health().record(error.into_render_failure());
                    None
                }
            };
        } else {
            self.bitmap = None;
        }
    }

    /// Explicitly clears the cached value and drops any resources.
    /// This should only be used in situations where you can't render to the cache and it needs to be
    /// temporarily disabled.
    fn clear(&mut self) {
        self.bitmap = None;
        self.retained = None;
        self.transient = None;
    }

    fn bitmap(&self) -> Option<BitmapInfo> {
        self.bitmap
            .clone()
            .or_else(|| self.retained.as_ref()?.bitmap())
            .or_else(|| {
                let (frame, width, height, handle) = self.transient.as_ref()?;
                (self.retention.frame == Some(*frame)).then_some(())?;
                Some(BitmapInfo {
                    width: *width,
                    height: *height,
                    handle: ruffle_render::bitmap::BitmapHandle(handle.upgrade()?),
                })
            })
    }

    fn finish_frame(&mut self, renderer: &mut dyn RenderBackend) {
        if !self.retention.retain {
            let transient = self.bitmap().map(|bitmap| {
                (
                    self.retention.frame.unwrap_or(0),
                    bitmap.width,
                    bitmap.height,
                    std::sync::Arc::downgrade(&bitmap.handle.0),
                )
            });
            self.clear();
            self.transient = transient;
            return;
        }
        if let Some(bitmap) = self.bitmap.take() {
            if let Some(lease) = renderer.retain_bitmap_cache(&bitmap.handle) {
                self.retained = Some(lease);
            } else {
                self.bitmap = Some(bitmap);
            }
        }
    }
}

#[cfg(test)]
mod bitmap_cache_tests {
    use super::*;
    use crate::bitmap::symbol_pixels::tests::renderer;

    #[test]
    fn a_sampling_revision_only_invalidates_rasters_with_a_target() {
        assert!(!CachedSampling::Disabled.invalidated(None));
        assert!(CachedSampling::Disabled.invalidated(Some(0)));
        assert!(!CachedSampling::Independent.invalidated(Some(42)));
        assert!(!CachedSampling::Independent.invalidated(None));
        assert!(!CachedSampling::Target(42).invalidated(Some(42)));
        assert!(CachedSampling::Target(42).invalidated(Some(43)));
        assert!(CachedSampling::Target(42).invalidated(None));
    }

    #[test]
    fn same_value_place_modify_preserves_the_parent_raster_and_changed_inputs_invalidate_it() {
        let player = crate::player::PlayerBuilder::new().build();
        player
            .lock()
            .unwrap()
            .mutate_with_update_context(|context| {
                let parent = MovieClip::new(context.stage.movie(), context.gc());
                let child = Graphic::empty(context);
                parent.replace_at_depth(context, child.into(), 1);
                parent.set_bitmap_cached_preference(true);
                let mut renderer = renderer(false);
                let mut clean_parent = || {
                    parent.base().clear_invalidate_flag();
                    parent
                        .base()
                        .bitmap_cache_mut()
                        .get_or_insert_default()
                        .update(
                            &mut renderer,
                            Matrix::IDENTITY,
                            8,
                            8,
                            8,
                            8,
                            Point::new(0, 0),
                            10,
                        );
                };
                let dirty = || {
                    parent
                        .base()
                        .bitmap_cache_mut()
                        .as_ref()
                        .unwrap()
                        .content_changed(&Matrix::IDENTITY, 8, 8)
                };
                // Parse an actual PlaceObject2 move at depth 1 with the identity matrix.
                let mut placement = swf::read::Reader::new(&[0x05, 1, 0, 0], 8)
                    .read_place_object_2_or_3(2)
                    .unwrap();
                let metrics = ruffle_render::profile::RenderMetrics::default();
                let _scope = ruffle_render::profile::enter(Some(&metrics));
                context.skip_redundant_place_notifications = false;
                clean_parent();
                child.apply_place_object(context, &placement);
                assert!(
                    dirty(),
                    "the control must retain the original timeline invalidation"
                );
                context.skip_redundant_place_notifications = true;
                clean_parent();
                child.apply_place_object(context, &placement);
                assert!(
                    !dirty(),
                    "a repeated timeline matrix dirtied the parent raster"
                );
                placement.matrix.as_mut().unwrap().tx = Twips::new(20);
                child.apply_place_object(context, &placement);
                assert!(
                    dirty(),
                    "a child's actual translation must invalidate the parent raster"
                );
                clean_parent();
                placement.matrix = None;
                placement.color_transform = Some(ColorTransform::IDENTITY);
                child.apply_place_object(context, &placement);
                assert!(
                    !dirty(),
                    "a repeated timeline color dirtied the parent raster"
                );
                placement.color_transform.as_mut().unwrap().r_add = 30;
                child.apply_place_object(context, &placement);
                assert!(
                    dirty(),
                    "a changed child color must invalidate the parent raster"
                );
                let counts = metrics.snapshot().work;
                assert_eq!(counts.place_same_matrix_notifications, 2);
                assert_eq!(counts.place_same_color_notifications, 1);
                assert_eq!(counts.place_same_parent_cache_dirties, 1);
                assert_eq!(counts.place_same_parent_cache_preserved, 2);

                // Replacing the underlying symbol or carrying other timeline state
                // keeps the original notification, even if color compares equal.
                clean_parent();
                placement.action = swf::PlaceObjectAction::Replace(2);
                child.apply_place_object(context, &placement);
                assert!(dirty());
                clean_parent();
                placement.action = swf::PlaceObjectAction::Modify;
                placement.ratio = Some(0);
                child.apply_place_object(context, &placement);
                assert!(dirty());

                // EditText explicitly invalidates its contents from set_matrix.
                // Its child's flag can still be set when a parent raster is rebuilt.
                let text = EditText::new(context, context.stage.movie(), 0.0, 0.0, 8.0, 8.0);
                parent.replace_at_depth(context, text.into(), 2);
                text.invalidate_cached_bitmap();
                clean_parent();
                placement.depth = 2;
                placement.ratio = None;
                placement.matrix = Some(swf::Matrix::IDENTITY);
                placement.color_transform = None;
                text.apply_place_object(context, &placement);
                assert!(
                    dirty(),
                    "the EditText matrix setter must invalidate its parent"
                );
            });
    }

    #[test]
    fn uncached_display_objects_reserve_only_a_pointer_for_bitmap_cache() {
        let base = DisplayObjectBase::default();
        let bytes = std::mem::size_of_val(&base.cell.borrow().cache);
        assert!(
            bytes <= size_of::<usize>(),
            "every display object reserves {bytes} bytes for its optional bitmap cache"
        );
    }

    #[test]
    fn bitmap_cache_follows_the_display_setting_before_and_after_rendering() {
        let player = crate::player::PlayerBuilder::new()
            .with_viewport_dimensions(64, 64, 1.0)
            .build();
        let mut player = player.lock().unwrap();
        player.mutate_with_update_context(|context| {
            let child = Graphic::empty(context);
            child.set_bitmap_cached_preference(true);
            assert!(child.is_bitmap_cached());
            assert!(
                child.base().cell.borrow().cache.is_none(),
                "setting cacheAsBitmap allocated raster state before the first draw"
            );
            context.stage.replace_at_depth(context, child.into(), 1);
        });
        player.render().unwrap();
        player.mutate_with_update_context(|context| {
            let Some(DisplayObject::Graphic(child)) = context.stage.child_by_depth(1) else {
                panic!("expected the cached shape on stage");
            };
            assert!(child.base().cell.borrow().cache.is_some());
            let copy = child.instantiate(context.gc());
            assert!(copy.is_bitmap_cached());
            assert!(copy.base().cell.borrow().cache.is_none());

            child.set_filters(Box::new([Filter::ColorMatrixFilter(Default::default())]));
            child.set_bitmap_cached_preference(false);
            child.base().reset_for_movie_load();
            assert!(child.is_bitmap_cached());
            assert!(child.base().cell.borrow().cache.is_some());
            child.set_filters(Box::default());
            assert!(!child.is_bitmap_cached());
            assert!(child.base().cell.borrow().cache.is_none());
        });
    }

    #[test]
    fn empty_filtered_child_does_not_expand_its_parents_bitmap_cache() {
        let player = crate::player::PlayerBuilder::new()
            .with_viewport_dimensions(64, 64, 1.0)
            .with_scale_mode(StageScaleMode::NoScale, true)
            .build();
        let mut player = player.lock().unwrap();
        player.mutate_with_update_context(|context| {
            let movie = context.stage.movie();
            let parent = MovieClip::new(movie, context.gc());
            parent.set_bitmap_cached_preference(true);
            let sibling = EditText::new(context, movie, 0.0, 0.0, 32.0, 16.0);
            parent.replace_at_depth(context, sibling.into(), 1);
            let empty = MovieClip::new(movie, context.gc());
            empty.set_filters(Box::new([Filter::BlurFilter(swf::BlurFilter {
                blur_x: swf::Fixed16::from_f32(4.0),
                blur_y: swf::Fixed16::from_f32(4.0),
                flags: swf::BlurFilterFlags::from_passes(1),
            })]));
            parent.replace_at_depth(context, empty.into(), 2);
            context.stage.replace_at_depth(context, parent.into(), 1);
        });
        player
            .render()
            .expect("an empty filtered child must not cause a cache size error");
        player.mutate_with_update_context(|context| {
            let parent = context
                .stage
                .child_by_depth(1)
                .unwrap()
                .as_container()
                .unwrap();
            let sibling = parent.child_by_depth(1).unwrap();
            let empty = parent.child_by_depth(2).unwrap().as_movie_clip().unwrap();
            let matrix = Matrix::IDENTITY;
            let bounds = |object: DisplayObject<'_>| {
                object.render_bounds_with_transform(&matrix, true, &matrix)
            };
            assert_eq!(bounds(empty.into()), Rectangle::INVALID);
            assert_eq!(bounds(parent.into()), bounds(sibling));

            let child = EditText::new(context, context.stage.movie(), 0.0, 0.0, 32.0, 16.0);
            empty.replace_at_depth(context, child.into(), 1);
            let filtered = bounds(empty.into());
            assert!(filtered.x_min < bounds(child.into()).x_min);
            assert!(filtered.x_max > bounds(child.into()).x_max);
            assert_eq!(bounds(parent.into()), filtered);
        });
        player.render().unwrap();
    }

    #[test]
    fn bitmap_cache_large_required_surface_is_admitted_by_renderer_not_silently_skipped() {
        let mut renderer = renderer(false);
        let mut cache = BitmapCache::default();
        cache.update(
            &mut renderer,
            Matrix::IDENTITY,
            2000,
            2000,
            2000,
            2000,
            Point::new(0, 0),
            10,
        );
        assert!(
            cache.bitmap().is_some(),
            "cacheAsBitmap/filter rasterization must not disappear at an arbitrary pixel budget"
        );
    }

    #[test]
    fn bitmap_cache_adaptive_retention_releases_changing_results_and_retains_stable_results() {
        let mut renderer = renderer(false);
        let mut cache = BitmapCache::default();
        for frame in 1..=38 {
            if frame <= 8 {
                cache.make_dirty();
            }
            let changed = cache.content_changed(&Matrix::IDENTITY, 8, 8);
            cache.retention.observe(frame, changed);
            cache.update(
                &mut renderer,
                Matrix::IDENTITY,
                8,
                8,
                8,
                8,
                Point::new(0, 0),
                10,
            );
            let result = cache.bitmap().unwrap();
            let visible_command = result.handle.clone();
            let weak = std::sync::Arc::downgrade(&result.handle.0);
            drop(result);
            cache.finish_frame(&mut renderer);
            assert!(
                weak.upgrade().is_some(),
                "visible command lost its transient result"
            );
            drop(visible_command);
            assert_eq!(
                cache.bitmap().is_some(),
                frame < 8 || frame == 38,
                "frame {frame}"
            );
            if (8..38).contains(&frame) {
                assert!(weak.upgrade().is_none());
            }
        }
    }

    #[test]
    fn bitmap_cache_cloned_display_objects_have_independent_raster_targets() {
        let mut renderer = renderer(false);
        let mut original = BitmapCache::default();
        original.update(
            &mut renderer,
            Matrix::IDENTITY,
            8,
            8,
            8,
            8,
            Point::new(0, 0),
            10,
        );
        let first = original.bitmap().unwrap();
        let mut cloned = original.clone();
        cloned.make_dirty();
        cloned.update(
            &mut renderer,
            Matrix::IDENTITY,
            8,
            8,
            8,
            8,
            Point::new(0, 0),
            10,
        );
        assert_ne!(
            first.handle,
            cloned.bitmap().unwrap().handle,
            "a clone would overwrite the original instance's cached pixels"
        );
    }

    #[test]
    fn bitmap_cache_transient_result_reuses_within_the_same_frame_only() {
        let mut renderer = renderer(false);
        let mut cache = BitmapCache::default();
        for frame in 1..=8 {
            cache.retention.observe(frame, true);
        }
        cache.update(
            &mut renderer,
            Matrix::IDENTITY,
            8,
            8,
            8,
            8,
            Point::new(0, 0),
            10,
        );
        let visible = cache.bitmap().unwrap();
        cache.finish_frame(&mut renderer);
        assert_eq!(cache.bitmap().unwrap().handle, visible.handle);
        cache.retention.observe(9, false);
        assert!(
            cache.bitmap().is_none(),
            "transient storage survived into another frame"
        );
    }

    #[test]
    fn bitmap_cache_profiles_why_a_new_target_was_needed() {
        #[derive(Debug)]
        struct Unavailable;
        impl ruffle_render::backend::BitmapCacheLease for Unavailable {
            fn bitmap(&self) -> Option<BitmapInfo> {
                None
            }
        }

        let metrics = ruffle_render::profile::RenderMetrics::default();
        let _scope = ruffle_render::profile::enter(Some(&metrics));
        let mut renderer = renderer(false);
        let mut cache = BitmapCache::default();
        let update = |cache: &mut BitmapCache, renderer: &mut dyn RenderBackend, size| {
            cache.update(
                renderer,
                Matrix::IDENTITY,
                size,
                size,
                size,
                size,
                Point::new(0, 0),
                10,
            );
        };
        update(&mut cache, &mut renderer, 8);
        update(&mut cache, &mut renderer, 8);
        update(&mut cache, &mut renderer, 12);
        for frame in 1..=8 {
            cache.retention.observe(frame, true);
        }
        let previous_frame = cache.bitmap().unwrap();
        cache.finish_frame(&mut renderer);
        cache.retention.observe(9, true);
        update(&mut cache, &mut renderer, 12);
        drop(previous_frame);
        cache.finish_frame(&mut renderer);
        cache.retention.observe(10, true);
        update(&mut cache, &mut renderer, 12);
        cache.clear();
        cache.retained = Some(std::sync::Arc::new(Unavailable));
        update(&mut cache, &mut renderer, 12);

        let work = metrics.snapshot().work;
        for reason in [
            "cache_target_fresh",
            "cache_target_resized",
            "cache_target_expired",
            "cache_target_still_live",
            "cache_target_lease_unavailable",
        ] {
            assert_eq!(
                work.entries()
                    .find(|(key, _)| *key == reason)
                    .map(|(_, n)| n),
                Some(1),
                "{reason}"
            );
        }
    }

    #[test]
    fn bitmap_cache_shader_replacement_invalidates_parent_even_when_mode_is_unchanged() {
        use ruffle_render::pixel_bender::{PixelBenderShader, PixelBenderShaderImpl};
        #[derive(Debug)]
        struct Shader(PixelBenderShader);
        impl PixelBenderShaderImpl for Shader {
            fn parsed_shader(&self) -> &PixelBenderShader {
                &self.0
            }
        }
        let shader = |name: &str| {
            PixelBenderShaderHandle(std::sync::Arc::new(Shader(PixelBenderShader {
                name: name.into(),
                version: 1,
                params: vec![],
                metadata: vec![],
                operations: vec![],
            })))
        };
        let player = crate::player::PlayerBuilder::new().build();
        player
            .lock()
            .unwrap()
            .mutate_with_update_context(|context| {
                let parent = MovieClip::new(context.stage.movie(), context.gc());
                let child = Graphic::empty(context);
                parent.replace_at_depth(context, child.into(), 1);
                parent.set_bitmap_cached_preference(true);
                child.set_blend_shader(Some(shader("first")));
                parent.base().clear_invalidate_flag();
                child.base().clear_invalidate_flag();
                let mut renderer = renderer(false);
                parent
                    .base()
                    .bitmap_cache_mut()
                    .get_or_insert_default()
                    .update(
                        &mut renderer,
                        Matrix::IDENTITY,
                        8,
                        8,
                        8,
                        8,
                        Point::new(0, 0),
                        10,
                    );
                child.set_blend_shader(Some(shader("replacement")));
                assert!(
                    parent
                        .base()
                        .bitmap_cache_mut()
                        .as_ref()
                        .unwrap()
                        .content_changed(&Matrix::IDENTITY, 8, 8)
                );
            });
    }

    #[test]
    fn bitmap_cache_retention_counts_frames_and_translation_reuses_rasterization() {
        let mut cache = BitmapCache::default();
        let mut renderer = renderer(false);
        for frame in 1..=7 {
            cache.make_dirty();
            for _ in 0..3 {
                cache.retention.observe(frame, true);
            }
            cache.update(
                &mut renderer,
                Matrix::IDENTITY,
                8,
                8,
                8,
                8,
                Point::new(0, 0),
                10,
            );
            cache.finish_frame(&mut renderer);
            assert!(cache.bitmap().is_some());
        }
        assert!(!cache.content_changed(
            &Matrix::translate(Twips::from_pixels(4.5), Twips::ZERO),
            8,
            8
        ));
        assert!(cache.content_changed(&Matrix::scale(2.0, 1.0), 8, 8));
    }
}

#[derive(Clone)]
pub struct RenderOptions {
    /// Whether to skip rendering masks.
    ///
    /// Masks are usually skipped when rendering, but when e.g. rendering
    /// the mask itself, it can't be skipped.
    ///
    /// Masks are skipped by default.
    pub skip_masks: bool,

    /// Whether to apply object's base transform.
    ///
    /// For instance, when calling BitmapData.draw, object's transform is not
    /// applied.
    ///
    /// Transform is applied by default.
    pub apply_transform: bool,

    /// Whether to apply base transform's matrix when rendering.
    ///
    /// Sometimes we need to render an object without applying its matrix, but
    /// with applying other parts of its transform (e.g. color transform).
    /// This happens e.g. when rendering alpha masks.
    ///
    /// Matrix is applied by default.
    pub apply_matrix: bool,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            apply_transform: true,
            skip_masks: true,
            apply_matrix: true,
        }
    }
}

#[derive(Clone, Collect, Debug)]
#[collect(no_drop)]
pub enum RenderMask<'gc> {
    /// There's no mask.
    None,

    /// Stencil masks are the classic, default masks used in Flash Player.
    ///
    /// The masker behaves like a stencil, and masks everything outside its
    /// rendered pixels irrespectively of the pixels themselves.
    /// The maskee acts like being masked with the masker's hit test image.
    Stencil(DisplayObject<'gc>),

    /// Alpha masks are the more advanced (and more intuitive) masks used when
    /// CAB is enabled.
    ///
    /// The maskee is being masked based on the value of the masker's alpha
    /// channel.
    Alpha(DisplayObject<'gc>),
}

#[derive(Clone, Collect)]
#[collect(no_drop)]
// Ensure this always has the same alignment as its subclasses (needed for `Gc` casts).
#[repr(align(8))]
pub struct DisplayObjectBase<'gc> {
    #[collect(require_static)]
    snapshots: snapshot::State,
    cell: RefCell<DisplayObjectBaseMut>,
    parent: Lock<Option<DisplayObject<'gc>>>,
    place_frame: Cell<u16>,
    depth: Cell<Depth>,
    ratio: Cell<u16>,
    name: Lock<Option<AvmString<'gc>>>,
    clip_depth: Cell<Depth>,

    // The transform of this display object.
    // (Split into several fields for easier access)
    matrix: Cell<Matrix>,
    color_transform: Cell<ColorTransform>,
    #[collect(require_static)]
    geometry: OnceCell<Box<DisplayObjectGeometry>>,
    tz: Cell<f64>,

    // Cached transform properties `_xscale`, `_yscale`, `_rotation`.
    // These are expensive to calculate, so they will be calculated and cached
    // when AS requests one of these properties.
    rotation: Cell<Degrees>,
    scale_x: Cell<Percent>,
    scale_y: Cell<Percent>,
    skew: Cell<f64>,

    /// The sound transform of sounds playing via this display object.
    sound_transform: Cell<SoundTransform>,

    /// The display object that we are being masked by.
    masker: Lock<Option<DisplayObject<'gc>>>,

    /// The display object we are currently masking.
    maskee: Lock<Option<DisplayObject<'gc>>>,

    meta_data: Lock<Option<Avm2Object<'gc>>>,

    /// The blend mode used when rendering this display object.
    /// Values other than the default `BlendMode::Normal` implicitly cause cache-as-bitmap behavior.
    blend_mode: Cell<ExtendedBlendMode>,

    #[collect(require_static)]

    /// The opaque background color of this display object.
    /// The bounding box of the display object will be filled with the given color. This also
    /// triggers cache-as-bitmap behavior. Only solid backgrounds are supported; the alpha channel
    /// is ignored.
    opaque_background: Cell<Option<Color>>,

    /// Bit flags for various display object properties.
    flags: Cell<DisplayObjectFlags>,
}

// Most display objects use only the 2D transform. Store geometry for these
// optional Flash properties on first use, with independent state per instance.
#[derive(Clone, Default)]
struct DisplayObjectGeometry {
    // Presence lives in DisplayObjectFlags, alongside the pending scroll flag.
    perspective_projection: Cell<PerspectiveProjection>,

    /// The 'internal' scroll rect used for rendering and methods like 'localToGlobal'.
    /// This is updated from 'pre_render'
    scroll_rect: Cell<Rectangle<Twips>>,

    /// The 'next' scroll rect, which we will copy to 'scroll_rect' from 'pre_render'.
    /// This is used by the ActionScript 'DisplayObject.scrollRect' getter, which sees
    /// changes immediately (without needing wait for a render)
    next_scroll_rect: Cell<Rectangle<Twips>>,

    /// Rectangle used for 9-slice scaling (`DisplayObject.scale9grid`).
    scaling_grid: Cell<Rectangle<Twips>>,
}

struct DisplayObjectBaseMut {
    filters: Box<[Filter]>,

    blend_shader: Option<PixelBenderShaderHandle>,

    /// Allocated on the first cached draw. A clone starts with its own empty raster.
    cache: Option<Box<BitmapCache>>,
}

impl Clone for DisplayObjectBaseMut {
    fn clone(&self) -> Self {
        Self {
            filters: self.filters.clone(),
            blend_shader: self.blend_shader.clone(),
            cache: None,
        }
    }
}

impl Default for DisplayObjectBase<'_> {
    fn default() -> Self {
        Self {
            snapshots: Default::default(),
            cell: RefCell::new(DisplayObjectBaseMut {
                filters: Default::default(),
                blend_shader: None,
                cache: None,
            }),
            parent: Default::default(),
            place_frame: Default::default(),
            depth: Default::default(),
            ratio: Default::default(),
            name: Lock::new(None),
            clip_depth: Default::default(),
            matrix: Default::default(),
            color_transform: Default::default(),
            geometry: Default::default(),
            tz: Cell::new(0.0),
            rotation: Cell::new(Degrees::from_radians(0.0)),
            scale_x: Cell::new(Percent::from_unit(1.0)),
            scale_y: Cell::new(Percent::from_unit(1.0)),
            skew: Cell::new(0.0),
            masker: Lock::new(None),
            maskee: Lock::new(None),
            meta_data: Lock::new(None),
            sound_transform: Default::default(),
            blend_mode: Default::default(),
            opaque_background: Default::default(),
            flags: Cell::new(DisplayObjectFlags::VISIBLE),
        }
    }
}

impl<'gc> DisplayObjectBase<'gc> {
    fn invalidate_render(&self) {
        self.invalidate_component(snapshot::Change::VISUAL);
    }

    fn invalidate_component(&self, change: snapshot::Change) {
        self.snapshots.changed(change);
        let mut bounds = change.intersects(
            snapshot::Change::TRANSFORM
                | snapshot::Change::VISUAL
                | snapshot::Change::FILTER
                | snapshot::Change::CHILDREN,
        ) && self.snapshots.invalidate_bounds();
        let mut propagate = self.snapshots.invalidate();
        let mut child = self.snapshots.observed_id();
        let mut reason = change;
        let mut parent = self.parent();
        while let Some(object) = parent {
            let base = object.base();
            // Merge the reason even for a second mutation before a render.
            base.snapshots.mark_child(child, reason, propagate);
            bounds = bounds && base.snapshots.invalidate_bounds();
            if !propagate && !bounds {
                break;
            }
            propagate = propagate && base.snapshots.invalidate();
            child = base.snapshots.observed_id();
            reason = snapshot::Change::CHILDREN;
            parent = base.parent();
        }
    }

    fn contains_flag(&self, flag: DisplayObjectFlags) -> bool {
        self.flags.get().contains(flag)
    }

    fn set_flag(&self, flag: DisplayObjectFlags, value: bool) {
        let mut flags = self.flags.get();
        flags.set(flag, value);
        if (self.flags.get() ^ flags).intersects(
            DisplayObjectFlags::VISIBLE
                | DisplayObjectFlags::HAS_SCROLL_RECT
                | DisplayObjectFlags::CACHE_AS_BITMAP
                | DisplayObjectFlags::AVM1_REMOVED,
        ) {
            let change = if flag.bits() == DisplayObjectFlags::VISIBLE.bits() {
                snapshot::Change::VISIBILITY
            } else {
                snapshot::Change::VISUAL
            };
            self.invalidate_component(change);
        }
        self.flags.set(flags);
    }

    /// Reset all properties that would be adjusted by a movie load.
    fn reset_for_movie_load(&self) {
        self.invalidate_render();
        let retained = DisplayObjectFlags::LOCK_ROOT;
        // Other buttons may still reference this object as an inactive state.
        // Movie replacement resets its contents, not those foreign references.
        let retained = retained | DisplayObjectFlags::BUTTON_STATE_ROOT;
        let retained = retained | DisplayObjectFlags::ORPHAN_WORKLIST_OBSERVED;
        // Movie replacement keeps the existing filter and raster state.
        let retained = retained | DisplayObjectFlags::BITMAP_CACHE_ENABLED;
        // The projection survives replacement. The previously rendered scroll
        // stays visible to coordinate queries until the next pre_render.
        let retained = retained
            | DisplayObjectFlags::HAS_PERSPECTIVE_PROJECTION
            | DisplayObjectFlags::RENDERED_SCROLL_RECT;
        let flags_to_keep = self.flags.get() & retained;
        self.flags.set(flags_to_keep | DisplayObjectFlags::VISIBLE);
    }

    fn depth(&self) -> Depth {
        self.depth.get()
    }

    fn set_depth(&self, depth: Depth) {
        if self.depth.get() != depth {
            if let Some(parent) = self.parent() {
                parent.base().snapshots.invalidate_child_layout();
            }
            self.invalidate_component(snapshot::Change::CHILDREN);
            self.depth.set(depth);
        }
    }

    fn place_frame(&self) -> u16 {
        self.place_frame.get()
    }

    fn set_place_frame(&self, frame: u16) {
        self.place_frame.set(frame);
    }

    fn transform(&self, apply_matrix: bool) -> Transform {
        Transform {
            matrix: if apply_matrix {
                self.matrix.get()
            } else {
                Matrix::IDENTITY
            },
            color_transform: self.color_transform.get(),
            perspective_projection: self.perspective_projection(),
            tz: self.tz.get(),
            display_target: None,
        }
    }

    pub fn matrix(&self) -> Matrix {
        self.matrix.get()
    }

    fn write_matrix(&self, matrix: Matrix) {
        let prior = self.matrix.get();
        // Signed zero compares equal as a float, but survives some affine
        // concatenations. A cached matrix must preserve those bits as well.
        if prior != matrix
            || [prior.a, prior.b, prior.c, prior.d].map(f32::to_bits)
                != [matrix.a, matrix.b, matrix.c, matrix.d].map(f32::to_bits)
        {
            self.invalidate_component(snapshot::Change::TRANSFORM);
        }
        self.matrix.set(matrix);
    }

    pub fn set_matrix(&self, matrix: Matrix) {
        self.write_matrix(matrix);
        self.set_scale_rotation_cached(false);
    }

    pub fn color_transform(&self) -> ColorTransform {
        self.color_transform.get()
    }

    pub fn set_color_transform(&self, color_transform: ColorTransform) {
        if self.color_transform.get() != color_transform {
            self.invalidate_component(snapshot::Change::COLOR);
        }
        self.color_transform.set(color_transform);
    }

    fn geometry_for_write(&self, needs_storage: bool) -> Option<&DisplayObjectGeometry> {
        if needs_storage {
            Some(self.geometry.get_or_init(Default::default))
        } else {
            self.geometry.get().map(Box::as_ref)
        }
    }

    fn scaling_grid(&self) -> Rectangle<Twips> {
        self.geometry
            .get()
            .map_or_else(Rectangle::default, |geometry| geometry.scaling_grid.get())
    }

    pub fn perspective_projection(&self) -> Option<PerspectiveProjection> {
        if !self.contains_flag(DisplayObjectFlags::HAS_PERSPECTIVE_PROJECTION) {
            return None;
        }
        self.geometry
            .get()
            .map(|geometry| geometry.perspective_projection.get())
    }

    pub fn set_perspective_projection(
        &self,
        perspective_projection: Option<PerspectiveProjection>,
    ) -> bool {
        let changed = self.perspective_projection() != perspective_projection;
        if changed {
            self.invalidate_component(snapshot::Change::TRANSFORM);
        }
        if let Some(value) = perspective_projection {
            self.geometry
                .get_or_init(Default::default)
                .perspective_projection
                .set(value);
        }
        self.set_flag(
            DisplayObjectFlags::HAS_PERSPECTIVE_PROJECTION,
            perspective_projection.is_some(),
        );
        changed
    }

    fn commit_scroll_rect(&self) -> bool {
        let enabled = self.has_scroll_rect();
        let committed = self.contains_flag(DisplayObjectFlags::RENDERED_SCROLL_RECT);
        let rect_changed = enabled && {
            let geometry = self.geometry.get_or_init(Default::default);
            let next = geometry.next_scroll_rect.get();
            geometry.scroll_rect.replace(next) != next
        };
        if enabled == committed {
            return rect_changed;
        }
        self.set_flag(DisplayObjectFlags::RENDERED_SCROLL_RECT, enabled);
        true
    }

    fn x(&self) -> Twips {
        self.matrix.get().tx
    }

    fn set_x(&self, x: Twips) -> bool {
        self.set_position(x, self.y())
    }

    fn y(&self) -> Twips {
        self.matrix.get().ty
    }

    fn set_y(&self, y: Twips) -> bool {
        self.set_position(self.x(), y)
    }

    fn set_position(&self, x: Twips, y: Twips) -> bool {
        let mut matrix = self.matrix.get();
        let changed = matrix.tx != x || matrix.ty != y;
        matrix.tx = x;
        matrix.ty = y;
        self.write_matrix(matrix);
        self.set_transformed_by_script(true);
        changed
    }

    fn z(&self) -> f64 {
        self.tz.get()
    }

    fn set_z(&self, tz: f64) -> bool {
        let changed = self.tz.get() != tz;
        self.set_transformed_by_script(true);
        if changed {
            self.invalidate_component(snapshot::Change::TRANSFORM);
        }
        self.tz.set(tz);
        changed
    }

    /// Caches the scale and rotation factors for this display object, if necessary.
    /// Calculating these requires heavy trig ops, so we only do it when `_xscale`, `_yscale` or
    /// `_rotation` is accessed.
    fn cache_scale_rotation(&self) {
        if !self.scale_rotation_cached() {
            let Matrix { a, b, c, d, .. } = self.matrix.get();
            let a = f64::from(a);
            let b = f64::from(b);
            let c = f64::from(c);
            let d = f64::from(d);

            // If this object's transform matrix is:
            // [[a c tx]
            //  [b d ty]]
            // After transformation, the X-axis and Y-axis will turn into the column vectors x' = <a, b> and y' = <c, d>.
            // We derive the scale, rotation, and skew values from these transformed axes.
            // The skew value is not exposed by ActionScript, but is remembered internally.
            // xscale = len(x')
            // yscale = len(y')
            // rotation = atan2(b, a)  (the rotation of x' from the normal x-axis).
            // skew = atan2(-c, d) - atan2(b, a)  (the signed difference between y' and x' rotation)

            // This can produce some surprising results due to the overlap between flipping/rotation/skewing.
            // For example, in Flash, using Modify->Transform->Flip Horizontal and then tracing _xscale, _yscale, and _rotation
            // will output 100, 100, and 180. (a horizontal flip could also be a 180 degree skew followed by 180 degree rotation!)
            let rotation_x = f64::atan2(b, a);
            let rotation_y = f64::atan2(-c, d);
            let scale_x = f64::sqrt(a * a + b * b);
            let scale_y = f64::sqrt(c * c + d * d);
            self.rotation.set(Degrees::from_radians(rotation_x));
            self.scale_x.set(Percent::from_unit(scale_x));
            self.scale_y.set(Percent::from_unit(scale_y));
            self.skew.set(rotation_y - rotation_x);
        }
    }

    fn rotation(&self) -> Degrees {
        self.cache_scale_rotation();
        self.rotation.get()
    }

    fn set_rotation(&self, degrees: Degrees) -> bool {
        self.set_transformed_by_script(true);
        self.cache_scale_rotation();
        let changed = self.rotation.get() != degrees;
        self.rotation.set(degrees);

        // FIXME - this isn't quite correct. In Flash player,
        // trying to set rotation to NaN does nothing if the current
        // matrix 'b' and 'd' terms are both zero. However, if one
        // of those terms is non-zero, then the entire matrix gets
        // modified in a way that depends on its starting values.
        // I haven't been able to figure out how to reproduce those
        // values, so for now, we never modify the matrix if the
        // rotation is NaN. Hopefully, there are no SWFs depending
        // on the weird behavior when b or d is non-zero.
        if degrees.into_radians().is_nan() {
            return changed;
        }

        let skew = self.skew.get();
        let cos_x = f64::cos(degrees.into_radians());
        let sin_x = f64::sin(degrees.into_radians());
        let cos_y = f64::cos(degrees.into_radians() + skew);
        let sin_y = f64::sin(degrees.into_radians() + skew);
        let scale_x = self.scale_x.get().unit();
        let scale_y = self.scale_y.get().unit();
        let mut matrix = self.matrix.get();
        matrix.a = (scale_x * cos_x) as f32;
        matrix.b = (scale_x * sin_x) as f32;
        matrix.c = (scale_y * -sin_y) as f32;
        matrix.d = (scale_y * cos_y) as f32;
        self.write_matrix(matrix);

        changed
    }

    fn scale_x(&self) -> Percent {
        self.cache_scale_rotation();
        self.scale_x.get()
    }

    fn set_scale_x(&self, mut value: Percent) -> bool {
        let changed = self.scale_x.get() != value;
        self.set_transformed_by_script(true);
        self.cache_scale_rotation();
        self.scale_x.set(value);

        // Note - in order to match Flash's behavior, the 'scale_x' field is set to NaN
        // (which gets reported back to ActionScript), but we treat it as 0 for
        // the purposes of updating the matrix
        if value.percent().is_nan() {
            value = 0.0.into();
        }

        // Similarly, a rotation of `NaN` can be reported to ActionScript, but we
        // treat it as 0.0 when calculating the matrix
        let mut rot = self.rotation.get().into_radians();
        if rot.is_nan() {
            rot = 0.0;
        }

        let cos = f64::cos(rot);
        let sin = f64::sin(rot);
        let mut matrix = self.matrix.get();
        matrix.a = (cos * value.unit()) as f32;
        matrix.b = (sin * value.unit()) as f32;
        self.write_matrix(matrix);

        changed
    }

    fn scale_y(&self) -> Percent {
        self.cache_scale_rotation();
        self.scale_y.get()
    }

    fn set_scale_y(&self, mut value: Percent) -> bool {
        let changed = self.scale_y.get() != value;
        self.set_transformed_by_script(true);
        self.cache_scale_rotation();
        self.scale_y.set(value);

        // Note - in order to match Flash's behavior, the 'scale_y' field is set to NaN
        // (which gets reported back to ActionScript), but we treat it as 0 for
        // the purposes of updating the matrix
        if value.percent().is_nan() {
            value = 0.0.into();
        }

        // Similarly, a rotation of `NaN` can be reported to ActionScript, but we
        // treat it as 0.0 when calculating the matrix
        let mut rot = self.rotation.get().into_radians();
        if rot.is_nan() {
            rot = 0.0;
        }

        let skew = self.skew.get();
        let cos = f64::cos(rot + skew);
        let sin = f64::sin(rot + skew);
        let mut matrix = self.matrix.get();
        matrix.c = (-sin * value.unit()) as f32;
        matrix.d = (cos * value.unit()) as f32;
        self.write_matrix(matrix);

        changed
    }

    fn name(&self) -> Option<AvmString<'gc>> {
        self.name.get()
    }

    fn set_name(this: &Write<Self>, name: AvmString<'gc>) {
        if this.name() != Some(name) {
            container::invalidate_child_names();
        }
        unlock!(this, Self, name).set(Some(name));
    }

    fn filters(&self) -> Ref<'_, [Filter]> {
        Ref::map(self.cell.borrow(), |c| &*c.filters)
    }

    fn set_filters(&self, filters: Box<[Filter]>) -> bool {
        let mut write = self.cell.borrow_mut();
        let changed = filters != write.filters;
        write.filters = filters;
        drop(write);
        if changed {
            self.invalidate_component(snapshot::Change::FILTER);
            self.recheck_cache_as_bitmap();
        }
        changed
    }

    fn alpha(&self) -> f64 {
        f64::from(self.color_transform().a_multiply)
    }

    fn set_alpha(&self, value: f64) -> bool {
        self.set_transformed_by_script(true);
        let value = Fixed8::from_f64(value);
        let mut tf = self.color_transform.get();
        let changed = tf.a_multiply != value;
        tf.a_multiply = value;
        if changed {
            self.invalidate_component(snapshot::Change::COLOR);
        }
        self.color_transform.set(tf);
        changed
    }

    fn clip_depth(&self) -> Depth {
        self.clip_depth.get()
    }

    fn set_clip_depth(&self, depth: Depth) {
        if self.clip_depth.get() <= 0 && depth > 0 {
            container::child_gained_clip_depth();
        }
        if self.clip_depth.get() != depth {
            if let Some(parent) = self.parent() {
                parent.base().snapshots.invalidate_child_layout();
            }
            self.invalidate_component(snapshot::Change::MASK);
        }
        self.clip_depth.set(depth);
    }

    fn parent(&self) -> Option<DisplayObject<'gc>> {
        self.parent.get()
    }

    /// You should almost always use `DisplayObject.set_parent` instead, which
    /// properly handles 'orphan' movie clips
    fn set_parent_ignoring_orphan_list(this: &Write<Self>, parent: Option<DisplayObject<'gc>>) {
        this.invalidate_component(snapshot::Change::TRANSFORM | snapshot::Change::VISUAL);
        this.wake_orphan_worklists();
        unlock!(this, Self, parent).set(parent)
    }

    fn avm1_removed(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::AVM1_REMOVED)
    }

    fn avm1_pending_removal(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::AVM1_PENDING_REMOVAL)
    }

    pub fn should_skip_next_enter_frame(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::SKIP_NEXT_ENTER_FRAME)
    }

    pub fn set_skip_next_enter_frame(&self, skip: bool) {
        if skip {
            // A cached stopped ancestor must still visit us to consume and
            // propagate this flag. This also covers SWF9 nested gotos and
            // loader completions outside the player's optimized scope.
            self.set_construction_clean(false);
            CONSTRUCTION_REVISION.set(CONSTRUCTION_REVISION.get().wrapping_add(1));
            if let Some(parent) = self.parent.get() {
                parent.invalidate_construction();
            }
        }
        self.set_flag(DisplayObjectFlags::SKIP_NEXT_ENTER_FRAME, skip);
    }

    fn set_avm1_removed(&self, value: bool) {
        self.set_flag(DisplayObjectFlags::AVM1_REMOVED, value);
    }

    fn set_avm1_pending_removal(&self, value: bool) {
        self.set_flag(DisplayObjectFlags::AVM1_PENDING_REMOVAL, value);
    }

    fn scale_rotation_cached(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::SCALE_ROTATION_CACHED)
    }

    fn set_scale_rotation_cached(&self, set_flag: bool) {
        let flags = if set_flag {
            self.flags.get() | DisplayObjectFlags::SCALE_ROTATION_CACHED
        } else {
            self.flags.get() - DisplayObjectFlags::SCALE_ROTATION_CACHED
        };
        self.flags.set(flags);
    }

    pub fn sound_transform(&self) -> SoundTransform {
        self.sound_transform.get()
    }

    pub fn set_sound_transform(&self, sound_transform: SoundTransform) {
        self.sound_transform.set(sound_transform);
    }

    fn visible(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::VISIBLE)
    }

    fn set_visible(&self, value: bool) -> bool {
        let changed = self.visible() != value;
        self.set_flag(DisplayObjectFlags::VISIBLE, value);
        changed
    }

    fn blend_mode(&self) -> ExtendedBlendMode {
        self.blend_mode.get()
    }

    fn set_blend_mode(&self, value: ExtendedBlendMode) -> bool {
        let changed = self.blend_mode.replace(value) != value;
        if changed {
            self.invalidate_render();
        }
        changed
    }

    fn blend_shader(&self) -> Option<PixelBenderShaderHandle> {
        self.cell.borrow().blend_shader.clone()
    }

    fn set_blend_shader(&self, value: Option<PixelBenderShaderHandle>) -> bool {
        let mut cell = self.cell.borrow_mut();
        let changed = cell.blend_shader != value;
        cell.blend_shader = value;
        changed
    }

    /// The opaque background color of this display object.
    /// The bounding box of the display object will be filled with this color.
    fn opaque_background(&self) -> Option<Color> {
        self.opaque_background.get()
    }

    /// The opaque background color of this display object.
    /// The bounding box of the display object will be filled with the given color. This also
    /// triggers cache-as-bitmap behavior. Only solid backgrounds are supported; the alpha channel
    /// is ignored.
    fn set_opaque_background(&self, value: Option<Color>) -> bool {
        let value = value.map(|mut color| {
            color.a = 255;
            color
        });
        let changed = self.opaque_background.get() != value;
        self.opaque_background.set(value);
        changed
    }

    fn is_root(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::IS_ROOT)
    }

    fn set_is_root(&self, value: bool) {
        self.set_flag(DisplayObjectFlags::IS_ROOT, value);
    }

    fn lock_root(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::LOCK_ROOT)
    }

    fn set_lock_root(&self, value: bool) {
        self.set_flag(DisplayObjectFlags::LOCK_ROOT, value);
    }

    fn transformed_by_script(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::TRANSFORMED_BY_SCRIPT)
    }

    fn set_transformed_by_script(&self, value: bool) {
        self.set_flag(DisplayObjectFlags::TRANSFORMED_BY_SCRIPT, value);
    }

    fn placed_by_avm1_script(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::PLACED_BY_AVM1_SCRIPT)
    }

    fn set_placed_by_avm1_script(&self, value: bool) {
        self.set_flag(DisplayObjectFlags::PLACED_BY_AVM1_SCRIPT, value);
    }

    fn placed_by_avm2_script(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::PLACED_BY_AVM2_SCRIPT)
    }

    fn set_placed_by_avm2_script(&self, value: bool) {
        self.set_flag(DisplayObjectFlags::PLACED_BY_AVM2_SCRIPT, value);
    }

    fn being_removed_by_avm2(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::BEING_REMOVED_BY_AVM2)
    }

    fn set_being_removed_by_avm2(&self, value: bool) {
        self.set_flag(DisplayObjectFlags::BEING_REMOVED_BY_AVM2, value);
    }

    fn construction_clean(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::CONSTRUCTION_CLEAN)
    }

    fn set_construction_clean(&self, clean: bool) {
        self.set_flag(DisplayObjectFlags::CONSTRUCTION_CLEAN, clean);
        if !clean {
            self.clear_lifecycle_cache();
            if self.contains_flag(DisplayObjectFlags::BUTTON_STATE_ROOT) {
                BUTTON_STATE_REVISION.set(BUTTON_STATE_REVISION.get().wrapping_add(1));
            }
        }
    }

    /// Clear a stale proof without announcing another mutation. In particular,
    /// epoch validation must not perpetually invalidate other hidden states.
    fn clear_lifecycle_cache(&self) {
        self.wake_orphan_worklists();
        self.set_flag(DisplayObjectFlags::CONSTRUCTION_CLEAN, false);
        self.set_enter_frame_idle(false);
        self.set_frame_scripts_idle(false);
    }

    pub(crate) fn observe_orphan_worklist(&self) -> usize {
        self.set_flag(DisplayObjectFlags::ORPHAN_WORKLIST_OBSERVED, true);
        self as *const Self as usize
    }

    fn wake_orphan_worklists(&self) {
        if self.contains_flag(DisplayObjectFlags::ORPHAN_WORKLIST_OBSERVED) {
            crate::orphan_manager::worklist::wake(self as *const Self as usize);
        }
    }

    fn mark_button_state_root(&self) {
        // Sticky even after reassignment: retaining an old marker only causes
        // conservative invalidation, including for shared or reparented states.
        self.set_flag(DisplayObjectFlags::BUTTON_STATE_ROOT, true);
        BUTTON_STATE_REVISION.set(BUTTON_STATE_REVISION.get().wrapping_add(1));
    }

    fn subtree_has_button(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::SUBTREE_HAS_BUTTON)
    }

    fn frame_scripts_idle(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::FRAME_SCRIPTS_IDLE)
    }

    fn set_frame_scripts_idle(&self, idle: bool) {
        self.set_flag(DisplayObjectFlags::FRAME_SCRIPTS_IDLE, idle);
    }

    fn enter_frame_idle(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::ENTER_FRAME_IDLE)
    }

    fn set_enter_frame_idle(&self, idle: bool) {
        self.set_flag(DisplayObjectFlags::ENTER_FRAME_IDLE, idle);
    }

    fn manual_frame_construct(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::MANUAL_FRAME_CONSTRUCT)
    }

    fn set_manual_frame_construct(&self, value: bool) {
        self.set_flag(DisplayObjectFlags::MANUAL_FRAME_CONSTRUCT, value);
    }

    fn is_bitmap_cached_preference(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::CACHE_AS_BITMAP)
    }

    fn set_bitmap_cached_preference(&self, value: bool) {
        self.set_flag(DisplayObjectFlags::CACHE_AS_BITMAP, value);
        self.recheck_cache_as_bitmap();
    }

    fn bitmap_cache_mut(&self) -> RefMut<'_, Option<Box<BitmapCache>>> {
        RefMut::map(self.cell.borrow_mut(), |c| &mut c.cache)
    }

    /// Invalidates a cached bitmap, if it exists.
    /// This may only be called once per frame - the first call will return true, regardless of
    /// if there was a cache.
    /// Any subsequent calls will return false, indicating that you do not need to invalidate the ancestors.
    /// This is reset during rendering.
    fn invalidate_cached_bitmap(&self) -> bool {
        if self.contains_flag(DisplayObjectFlags::CACHE_INVALIDATED) {
            return false;
        }
        if let Some(cache) = &mut *self.bitmap_cache_mut() {
            cache.make_dirty();
        }
        self.set_flag(DisplayObjectFlags::CACHE_INVALIDATED, true);
        true
    }

    fn clear_invalidate_flag(&self) {
        self.set_flag(DisplayObjectFlags::CACHE_INVALIDATED, false);
    }

    fn recheck_cache_as_bitmap(&self) {
        let mut write = self.cell.borrow_mut();
        let should_cache = self.is_bitmap_cached_preference() || !write.filters.is_empty();
        self.set_flag(DisplayObjectFlags::BITMAP_CACHE_ENABLED, should_cache);
        if !should_cache {
            write.cache = None;
        }
    }

    fn instantiated_by_timeline(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::INSTANTIATED_BY_TIMELINE)
    }

    fn set_instantiated_by_timeline(&self, value: bool) {
        self.set_flag(DisplayObjectFlags::INSTANTIATED_BY_TIMELINE, value);
    }

    fn has_scroll_rect(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::HAS_SCROLL_RECT)
    }

    fn set_has_scroll_rect(&self, value: bool) {
        self.set_flag(DisplayObjectFlags::HAS_SCROLL_RECT, value);
    }

    fn has_explicit_name(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::HAS_EXPLICIT_NAME)
    }

    fn set_has_explicit_name(&self, value: bool) {
        self.set_flag(DisplayObjectFlags::HAS_EXPLICIT_NAME, value);
    }

    fn masker(&self) -> Option<DisplayObject<'gc>> {
        self.masker.get()
    }

    fn set_masker(this: &Write<Self>, node: Option<DisplayObject<'gc>>) {
        this.invalidate_component(snapshot::Change::MASK);
        unlock!(this, Self, masker).set(node);
    }

    fn maskee(&self) -> Option<DisplayObject<'gc>> {
        self.maskee.get()
    }

    fn set_maskee(this: &Write<Self>, node: Option<DisplayObject<'gc>>) {
        this.invalidate_component(snapshot::Change::MASK);
        unlock!(this, Self, maskee).set(node);
    }

    fn meta_data(&self) -> Option<Avm2Object<'gc>> {
        self.meta_data.get()
    }

    fn set_meta_data(this: &Write<Self>, value: Avm2Object<'gc>) {
        unlock!(this, Self, meta_data).set(Some(value));
    }

    pub fn has_matrix3d_stub(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::HAS_MATRIX3D_STUB)
    }

    pub fn set_has_matrix3d_stub(&self, value: bool) {
        self.set_flag(DisplayObjectFlags::HAS_MATRIX3D_STUB, value)
    }
}

/// Indicates which kind of bounds should be returned by `self_bounds`.
/// In most cases `BoundsMode::Engine` should be used.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum BoundsMode {
    /// The bounds visible on the stage (e.g. takes MorphShape ratio into
    /// account). Used for hit testing and rendering.
    Engine,

    /// The bounds returned by ActionScript (e.g. doesn't take MorphShape
    /// ratio into account - always uses ratio 0 AKA start shape).
    /// This is used in AVM1 in MovieClip::getBounds(), getRect(), _width, _height, hitTest (object)
    /// Used in AVM2 in DO::getBounds(), width, height, hitTestObject()
    /// Used in both AVM1 and AVM2 for Transform.pixelBounds.
    Script,

    /// Like `BoundsMode::Script`, but excludes drawing and shape strokes from
    /// the final bounds. This is used to implement AVM2 `DisplayObject.getRect`
    ScriptWithoutStrokes,
}

impl BoundsMode {
    pub fn includes_strokes(self) -> bool {
        // All bounds modes except `ScriptWithoutStrokes` include strokes.
        !matches!(self, BoundsMode::ScriptWithoutStrokes)
    }
}

struct DrawCacheInfo {
    bitmap: BitmapInfo,
    dirty: bool,
    base_transform: Transform,
    bounds: Rectangle<Twips>,
    draw_offset: Point<i32>,
    filters: Vec<Filter>,
}

fn invalidate_bitmap(this: DisplayObject<'_>, change: snapshot::Change) {
    this.base().invalidate_component(change);
    invalidate_raster(this);
}

/// Keep the setter's own invalidation (including EditText) and observe only the
/// subsequent timeline notification to the immediate parent.
fn invalidate_placement_parent(
    parent: DisplayObject<'_>,
    same_value: bool,
    property: snapshot::Change,
    skip_redundant: bool,
) {
    if same_value {
        ruffle_render::profile::work(|w| {
            if property == snapshot::Change::TRANSFORM {
                w.place_same_matrix_notifications += 1;
            } else {
                w.place_same_color_notifications += 1;
            }
            let base = parent.base();
            if !base.contains_flag(DisplayObjectFlags::CACHE_INVALIDATED)
                && base.cell.borrow().cache.as_ref().is_some_and(|cache| {
                    !cache.matrix_a.is_nan() && (cache.bitmap.is_some() || cache.retained.is_some())
                })
            {
                if skip_redundant {
                    w.place_same_parent_cache_preserved += 1;
                } else {
                    w.place_same_parent_cache_dirties += 1;
                }
            }
        });
        if skip_redundant {
            return;
        }
    }
    parent.invalidate_cached_bitmap();
}

// A typed transform, color or visibility edit already notified the stage
// snapshot. Only the ancestors' raster caches still need the notification.
fn invalidate_raster(this: DisplayObject<'_>) {
    let mut object = Some(this);
    while let Some(current) = object {
        if !current.base().invalidate_cached_bitmap() {
            break;
        }
        object = current.parent();
    }
}

pub fn render_base<'gc>(
    this: DisplayObject<'gc>,
    context: &mut RenderContext<'_, 'gc>,
    options: RenderOptions,
) {
    // Most continuously changing trees never record a block. Keep leaf draws
    // on the original small path in that case. Containers still check their
    // eligibility so unsupported ancestors cannot admit descendant snapshots.
    if !context.snapshot_allowed
        || (!context.snapshot_recording
            && this.as_container().is_none_or(|c| c.num_children() == 0))
    {
        render_base_inner(this, context, options);
    } else {
        render_snapshot(this, context, options);
    }
}

fn render_snapshot<'gc>(
    this: DisplayObject<'gc>,
    context: &mut RenderContext<'_, 'gc>,
    options: RenderOptions,
) {
    let base = this.base();
    let planar = matches!(
        this,
        DisplayObject::MovieClip(_)
            | DisplayObject::Graphic(_)
            | DisplayObject::Stage(_)
            | DisplayObject::LoaderDisplay(_)
            | DisplayObject::Bitmap(_)
    ) && options.apply_transform
        && options.apply_matrix
        && !context.is_offscreen
        && this.blend_mode() != ExtendedBlendMode::Shader
        && base.scaling_grid() == Rectangle::default()
        && (base.perspective_projection().is_none()
            || (matches!(this, DisplayObject::Stage(_))
                && base.perspective_projection() == Some(Default::default()))
            || (this.is_root()
                && base.perspective_projection()
                    == Some(PerspectiveProjection {
                        field_of_view: 55.0,
                        center: (
                            this.movie().width().to_pixels() / 2.0,
                            this.movie().height().to_pixels() / 2.0,
                        ),
                    })))
        && base.tz.get() == 0.0
        && !base.has_matrix3d_stub();
    let allowed = context.snapshot_allowed;
    context.snapshot_allowed &= planar;
    // A reference mask has an independent ancestry, and a raster cache can be
    // reclaimed between frames. Recheck their wrappers while reusing the body.
    let eligible = planar
        && options.skip_masks
        && !this.is_bitmap_cached()
        && this.masker().is_none()
        && this.blend_mode() == ExtendedBlendMode::Normal;
    if !eligible {
        context.snapshot_barriers += 1;
    }
    let candidate = context.snapshots.is_some()
        && eligible
        && !context.commands.drawing_mask()
        && this.maskee().is_none()
        && matches!(
            this,
            DisplayObject::MovieClip(_) | DisplayObject::LoaderDisplay(_)
        )
        && this.as_container().is_some_and(|c| {
            c.num_children() >= 8 || (!context.snapshot_recording && c.num_children() != 0)
        });
    let prepared = if candidate {
        let dimensions = context.renderer.viewport_dimensions();
        let key = snapshot::Key {
            mask_geometry: false,
            generation: base.snapshots.generation.get(),
            inherited: context.transform_stack.transform(),
            own: base.transform(true),
            viewport: (
                dimensions.width,
                dimensions.height,
                dimensions.scale_factor.to_bits(),
            ),
            view: context.stage.view_bounds(),
            quality: context.stage.quality(),
        };
        let Some(node) = base
            .snapshots
            .node(context.snapshots.as_deref_mut().unwrap())
        else {
            render_base_inner(this, context, options);
            context.snapshot_allowed = allowed;
            return;
        };
        let hit = node
            .entry
            .borrow()
            .as_ref()
            .filter(|e| e.key == key)
            .map(|e| e.commands.clone());
        if let Some(commands) = hit {
            context.snapshots.as_deref_mut().unwrap().touch(&node);
            context
                .commands
                .push(ruffle_render::commands::Command::Shared(commands));
            ruffle_render::profile::work(|w| w.snapshot_hits += 1);
            context.snapshot_allowed = allowed;
            return;
        }
        node.entry.borrow_mut().take();
        let mut observed = node.observed.borrow_mut();
        let changed = observed.as_ref().is_some_and(|old| *old != key);
        if observed.is_none() || changed {
            *observed = Some(key.clone());
            node.retry_recording.set(0);
        }
        drop(observed);
        let live = node.retry_recording.get() > context.render_epoch;
        if live {
            context.snapshot_barriers += 1;
        }
        if changed || live {
            render_base_inner(this, context, options);
            context.snapshot_allowed = allowed;
            return;
        }
        ruffle_render::profile::work(|w| w.snapshot_misses += 1);
        Some((
            node,
            key,
            std::mem::take(&mut context.commands),
            context.snapshot_barriers,
        ))
    } else {
        None
    };
    let recording = context.snapshot_recording;
    context.snapshot_recording |= prepared.is_some();
    render_base_inner(this, context, options);
    context.snapshot_recording = recording;
    if let Some((node, key, original, barriers)) = prepared {
        let commands = std::rc::Rc::new(std::mem::replace(&mut context.commands, original));
        if context.snapshot_barriers != barriers {
            // A stable wrapper around a live child still paints its child
            // directory. Retry a whole-subtree recording after a key change
            // or a bounded interval for resources that become resident.
            node.retry_recording.set(
                context
                    .render_epoch
                    .saturating_add(snapshot::LIVE_RETRY_FRAMES),
            );
        }
        let stored = context.snapshot_barriers == barriers
            && context.snapshots.as_deref_mut().unwrap().insert(
                &node,
                snapshot::Entry {
                    key,
                    commands: commands.clone(),
                },
            );
        if stored {
            context
                .commands
                .push(ruffle_render::commands::Command::Shared(commands));
        } else {
            context.commands.append(
                std::rc::Rc::try_unwrap(commands).expect("uncached block has no other owner"),
            );
        }
    }
    context.snapshot_allowed = allowed;
}

fn classify_display<'gc>(
    this: DisplayObject<'gc>,
    context: &mut RenderContext<'_, 'gc>,
) -> Option<std::sync::Arc<ruffle_render::transform::DisplayTarget>> {
    let classify = context.display_sampling?.classify;
    if context.commands.drawing_mask() {
        return None;
    }
    let bitmap = this.as_bitmap();
    let clip = this.as_movie_clip();
    if bitmap.is_none() && clip.is_none() {
        return None;
    }
    let class = bitmap
        .and_then(|b| b.bitmap_data().object2())
        .map(|o| o.instance_class())
        .or_else(|| this.object2().map(|o| o.instance_class()))?;
    let name = class.name();
    let ns = name.namespace().as_uri_opt()?;
    let local = name.local_name();
    let movie = class
        .translation_unit()
        .map(|unit| unit.movie())
        .unwrap_or_else(|| this.movie());
    let consulted_parents = Cell::new(false);
    let all_parent_names = |visit: &mut dyn FnMut(&str, &str) -> bool| {
        consulted_parents.set(true);
        let mut parent = this.parent();
        for _ in 0..32 {
            let Some(p) = parent else {
                break;
            };
            if let Some(object) = p.object2() {
                // Keep names borrowed. Formatting a qualified name here used
                // to allocate a new AVM string for every ancestor of every icon.
                let class = object.instance_class().name();
                let uri = class.namespace().as_uri_opt();
                let package = uri.as_ref().map(|s| s.to_utf8_lossy());
                if !visit(
                    package.as_deref().unwrap_or(""),
                    &class.local_name().to_utf8_lossy(),
                ) {
                    return false;
                }
            }
            if let Some(name) = p.name()
                && !visit("", &name.to_utf8_lossy())
            {
                return false;
            }
            parent = p.parent();
        }
        true
    };
    let classified = classify(&ruffle_render::transform::DisplayObjectInfo {
        package: &ns.to_utf8_lossy(),
        class: &local.to_utf8_lossy(),
        movie_url: if movie.is_from_bytes() {
            ""
        } else {
            movie.url()
        },
        movie_data: movie.data(),
        movie_id: movie.movie_id(),
        is_bitmap: bitmap.is_some(),
        current: clip.map_or(1, |c| c.current_frame()),
        total: clip.map_or(1, |c| c.header_frames()),
        all_parent_names: &all_parent_names,
    });
    // A rejected card may later move under a body wrapper (or vice versa).
    // Both ancestry-dependent decisions and actual targets stay live while
    // sibling slots can reuse their ordinary display commands.
    if consulted_parents.get() || classified.is_some() {
        context.snapshot_barriers += 1;
    }
    let mut target = classified?;
    let player = if bitmap.is_some() {
        // Some loaders replace the single Bitmap each tick. Its parent is
        // the playback instance. Sibling Bitmaps can run independently.
        this.parent()
            .filter(|p| p.as_container().is_some_and(|c| c.num_children() == 1))
            .unwrap_or(this)
    } else {
        this
    };
    target.instance = player.base().snapshots.id();
    if target.rasterized {
        if !this.filters().is_empty() || this.opaque_background().is_some() {
            return None;
        }
        // A single-frame export wrapper commonly holds a multi-frame clip.
        // Use its timeline so repeated image dimensions cannot freeze motion.
        let mut node = this;
        for _ in 0..8 {
            if target.count > 1 {
                break;
            }
            let children = node.as_container()?;
            // Multiple independent timelines have no unambiguous loop
            // boundary. Keep the original subtree in this case.
            if children.num_children() != 1 {
                return None;
            }
            let clip = children.child_by_index(0)?.as_movie_clip()?;
            target.count = u32::from(clip.header_frames().max(1));
            target.frame = u32::from(clip.current_frame().saturating_sub(1));
            node = clip.into();
        }
        if target.count <= 1 {
            return None;
        }
        // Rotation, reflection and skew are already baked into the raster.
        // Translation and the outer tint are applied by the original draw.
        let matrix = context.transform_stack.transform().matrix * this.base().matrix();
        let mut hash = std::hash::DefaultHasher::new();
        (
            target.group,
            [matrix.a, matrix.b, matrix.c, matrix.d].map(f32::to_bits),
            context.stage.quality() as u8,
        )
            .hash(&mut hash);
        target.group = std::hash::Hasher::finish(&hash);
    }
    Some(std::sync::Arc::new(target))
}

fn render_base_inner<'gc>(
    this: DisplayObject<'gc>,
    context: &mut RenderContext<'_, 'gc>,
    options: RenderOptions,
) {
    this.base().snapshots.visited();
    ruffle_render::profile::work(|w| w.tree_visits += 1);
    if options.skip_masks && this.maskee().is_some() {
        // Skip rendering masks (unless we are rendering one explicitly).
        return;
    }

    let mut target = if options.apply_transform {
        classify_display(this, context)
    } else {
        None
    };
    let rasterize = target.as_ref().is_some_and(|t| t.rasterized);
    context.has_display_target |= target.is_some();
    if options.apply_transform {
        let mut transform = this.base().transform(options.apply_matrix);
        if !rasterize {
            transform.display_target = target.clone();
        }
        context.transform_stack.push(&transform);
    }

    let blend_mode = this.blend_mode();
    let original_commands = if blend_mode != ExtendedBlendMode::Normal {
        Some(std::mem::take(&mut context.commands))
    } else {
        None
    };

    let use_cache = if context.use_bitmap_cache {
        rasterize || this.is_bitmap_cached()
    } else {
        !this.filters().is_empty()
    };
    let cache_info = if use_cache {
        if !context.is_offscreen
            && let Some(cache) = context.snapshots.as_deref_mut()
        {
            this.base().snapshots.node(cache);
        }
        let mut cache_info: Option<DrawCacheInfo> = None;
        let base_transform = context.transform_stack.transform();
        let view_matrix = context.filter_view_matrix();
        let bounds: Rectangle<Twips> = this.render_bounds_with_transform(
            &base_transform.matrix,
            false, // we want to do the filter growth for this object ourselves, to know the offsets
            &view_matrix,
        );
        let swf_version = this.swf_version();
        let base = this.base();
        let filter_revision = base.snapshots.revision(snapshot::Change::FILTER);
        let mut storage = base.cell.borrow_mut();
        let DisplayObjectBaseMut {
            cache,
            filters: source_filters,
            ..
        } = &mut *storage;
        // Draw-local filters must not read or replace a raster retained by the stage.
        let mut local_cache;
        let cache = if context.use_bitmap_cache && !rasterize {
            base.contains_flag(DisplayObjectFlags::BITMAP_CACHE_ENABLED)
                .then(|| cache.get_or_insert_default().as_mut())
        } else {
            local_cache = BitmapCache::default();
            Some(&mut local_cache)
        };
        if let Some(cache) = cache {
            if cache
                .sampling
                .invalidated(context.display_sampling.map(|s| s.revision))
            {
                cache.clear();
                cache.make_dirty();
            }
            let width = bounds.width().to_pixels().ceil().max(0.0);
            let height = bounds.height().to_pixels().ceil().max(0.0);
            if width <= u16::MAX as f64 && height <= u16::MAX as f64 {
                let width = width as u32;
                let height = height as u32;
                let filter_space = (filter_revision, [view_matrix.a, view_matrix.d]);
                if !source_filters.is_empty() && cache.filter_space != Some(filter_space) {
                    cache.make_dirty();
                    cache.filter_space = Some(filter_space);
                }
                if cache.quality != Some(context.stage.quality()) {
                    cache.make_dirty();
                    cache.quality = Some(context.stage.quality());
                }
                let changed = cache.sample_count != context.renderer.stage_sample_count()
                    || cache.content_changed(&base_transform.matrix, width, height);
                cache.retention.observe(context.render_epoch, changed);
                if changed || cache.bitmap().is_none() {
                    let mut filters: Vec<Filter> = source_filters
                        .iter()
                        .filter(|f| !f.impotent())
                        .cloned()
                        .collect();
                    let mut filter_rect = Rectangle {
                        x_min: Twips::ZERO,
                        x_max: Twips::from_pixels_i32(width as i32),
                        y_min: Twips::ZERO,
                        y_max: Twips::from_pixels_i32(height as i32),
                    };
                    for filter in &mut filters {
                        // Intermediate display transforms affect the geometry, not the filter size.
                        filter.scale(view_matrix.a, view_matrix.d);
                        filter_rect = filter.calculate_dest_rect(filter_rect);
                    }
                    let filter_rect = Rectangle {
                        x_min: filter_rect.x_min.to_pixels().floor() as i32,
                        x_max: filter_rect.x_max.to_pixels().ceil() as i32,
                        y_min: filter_rect.y_min.to_pixels().floor() as i32,
                        y_max: filter_rect.y_max.to_pixels().ceil() as i32,
                    };
                    let draw_offset = Point::new(filter_rect.x_min, filter_rect.y_min);
                    cache.update(
                        context.renderer,
                        base_transform.matrix,
                        width,
                        height,
                        filter_rect.width() as u32,
                        filter_rect.height() as u32,
                        draw_offset,
                        swf_version,
                    );
                    cache_info = cache.bitmap().map(|bitmap| DrawCacheInfo {
                        bitmap,
                        dirty: true,
                        base_transform,
                        bounds,
                        draw_offset,
                        filters,
                    });
                } else {
                    cache_info = cache.bitmap().map(|bitmap| DrawCacheInfo {
                        bitmap,
                        dirty: false,
                        base_transform,
                        bounds,
                        draw_offset: cache.draw_offset,
                        filters: Vec::new(),
                    });
                }
            } else {
                context
                    .renderer
                    .health()
                    .record(ruffle_render::error::RenderFailure::new(
                        ruffle_render::error::RenderFailureKind::Validation,
                        "cacheAsBitmap/filter bounds exceed native texture limits",
                    ));
                cache.clear();
                cache_info = None;
            }
        }
        cache_info
    } else {
        None
    };

    // We can't hold `cache` (which will hold `base`), so this is split up
    if let Some(cache_info) = cache_info {
        // In order to render an object to a texture, we need to draw its entire bounds.
        // Calculate the offset from tx/ty in order to accommodate any drawings that extend the bounds
        // negatively
        let offset_x = cache_info.bounds.x_min - cache_info.base_transform.matrix.tx
            + Twips::from_pixels_i32(cache_info.draw_offset.x);
        let offset_y = cache_info.bounds.y_min - cache_info.base_transform.matrix.ty
            + Twips::from_pixels_i32(cache_info.draw_offset.y);

        let mut sampled = target.is_some();
        if cache_info.dirty {
            ruffle_render::profile::work(|w| w.cache_redraws += 1);
            let mut transform_stack = TransformStack::new();
            transform_stack.push(&Transform {
                color_transform: Default::default(),
                matrix: Matrix {
                    tx: -offset_x,
                    ty: -offset_y,
                    ..cache_info.base_transform.matrix
                },
                perspective_projection: cache_info.base_transform.perspective_projection,
                tz: Default::default(),
                display_target: target.clone().filter(|_| !rasterize),
            });
            let mut offscreen_context = RenderContext {
                render_epoch: context.render_epoch,
                snapshots: None,
                snapshot_allowed: false,
                snapshot_barriers: 0,
                snapshot_recording: false,
                display_sampling: context.display_sampling,
                has_display_target: false,
                renderer: context.renderer,
                commands: CommandList::new(),
                cache_draws: context.cache_draws,
                gc_context: context.gc_context,
                library: context.library,
                ui: context.ui,
                transform_stack: &mut transform_stack,
                is_offscreen: true,
                use_bitmap_cache: context.use_bitmap_cache,
                stage: context.stage,
            };
            this.render_self(&mut offscreen_context);
            sampled |= offscreen_context.has_display_target;
            if rasterize {
                if let Some(key) = offscreen_context
                    .renderer
                    .display_raster_key(&offscreen_context.commands)
                {
                    if let Some(t) = target.as_mut() {
                        std::sync::Arc::make_mut(t).raster_hash = key;
                    }
                } else {
                    target = None;
                }
            }
            offscreen_context.cache_draws.push(BitmapCacheEntry {
                handle: cache_info.bitmap.handle.clone(),
                commands: offscreen_context.commands,
                clear: this.opaque_background().unwrap_or_default(),
                filters: cache_info.filters,
            });
        } else {
            ruffle_render::profile::work(|w| w.cache_hits += 1);
        }

        if context.use_bitmap_cache
            && let Some(cache) = &mut *this.base().bitmap_cache_mut()
        {
            if cache_info.dirty && !rasterize {
                cache.sampling = match context.display_sampling {
                    None => CachedSampling::Disabled,
                    Some(s) if sampled => CachedSampling::Target(s.revision),
                    Some(_) => CachedSampling::Independent,
                };
            }
            // A clean child can be painted into a newly recorded parent.
            // Preserve its dependency even when no child draw was traversed.
            context.has_display_target |= matches!(cache.sampling, CachedSampling::Target(_));
            cache.finish_frame(context.renderer);
        }

        // When rendering it back, ensure we're only keeping the translation - scale/rotation is within the image already
        apply_standard_mask_and_scroll(
            this,
            context,
            |context| {
                let region = cache_info.bitmap.full_region();
                context.commands.render_bitmap(
                    cache_info.bitmap.handle,
                    Transform {
                        matrix: Matrix {
                            tx: context.transform_stack.transform().matrix.tx + offset_x,
                            ty: context.transform_stack.transform().matrix.ty + offset_y,
                            ..Default::default()
                        },
                        color_transform: cache_info.base_transform.color_transform,
                        perspective_projection: cache_info.base_transform.perspective_projection,
                        tz: cache_info.base_transform.tz,
                        display_target: target.filter(|_| rasterize),
                    },
                    true,
                    PixelSnapping::Always, // cacheAsBitmap forces pixel snapping
                    region,
                )
            },
            &options,
        );
    } else {
        if let Some(background) = this.opaque_background() {
            // This is intended for use with cacheAsBitmap, but can be set for non-cached objects too
            // It wants the entire bounding box to be cleared before any draws happen
            let bounds: Rectangle<Twips> = this.render_bounds_with_transform(
                &context.transform_stack.transform().matrix,
                true,
                &context.filter_view_matrix(),
            );
            context
                .commands
                .draw_rect(background, Matrix::create_box_from_rectangle(&bounds));
        }
        apply_standard_mask_and_scroll(
            this,
            context,
            |context| this.render_self(context),
            &options,
        );
    }

    if let Some(original_commands) = original_commands {
        let sub_commands = std::mem::replace(&mut context.commands, original_commands);
        // If there's nothing to draw, throw away the blend entirely.
        if !sub_commands.is_empty() {
            let render_blend_mode = if let ExtendedBlendMode::Shader = blend_mode {
                // Note - Flash appears to let you set blend mode to shader
                // without having blend shader set.  In this case, Flash seems
                // to fall back to a normal blend.
                if let Some(shader) = this.blend_shader() {
                    RenderBlendMode::Shader(shader)
                } else {
                    RenderBlendMode::Builtin(swf::BlendMode::Normal)
                }
            } else {
                RenderBlendMode::Builtin(blend_mode.try_into().unwrap())
            };
            context.commands.blend(sub_commands, render_blend_mode);
        }
    }

    if options.apply_transform {
        context.transform_stack.pop();
    }
}

/// This applies the **standard** method of `mask` and `scrollRect`.
///
/// It uses the stencil buffer so that any pixel drawn in the mask will allow the inner contents to show.
/// This is what is used for most cases, except for cacheAsBitmap-on-cacheAsBitmap.
pub fn apply_standard_mask_and_scroll<'gc, F>(
    this: DisplayObject<'gc>,
    context: &mut RenderContext<'_, 'gc>,
    draw: F,
    options: &RenderOptions,
) where
    F: FnOnce(&mut RenderContext<'_, 'gc>),
{
    let scroll_rect_matrix = if let Some(rect) = this.scroll_rect() {
        let cur_transform = context.transform_stack.transform();
        // The matrix we use for actually drawing a rectangle for cropping purposes
        // Note that we do *not* apply the translation yet
        Some(
            cur_transform.matrix
                * Matrix::scale(
                    rect.width().to_pixels() as f32,
                    rect.height().to_pixels() as f32,
                ),
        )
    } else {
        None
    };

    if let Some(rect) = this.scroll_rect() {
        // Translate everything that we render (including DisplayObject.mask)
        context.transform_stack.push(&Transform {
            display_target: None,
            matrix: Matrix::translate(-rect.x_min, -rect.y_min),
            color_transform: Default::default(),
            perspective_projection: None,
            tz: 0.0,
        });
    }

    let mask = this.get_render_mask();
    let mut mask_transform = ruffle_render::transform::Transform::default();
    if let RenderMask::Stencil(m) | RenderMask::Alpha(m) = mask {
        if options.apply_transform {
            mask_transform.matrix = this.global_to_local_matrix().unwrap_or_default();
        }
        mask_transform.matrix *= m.local_to_global_matrix();
    }
    if let RenderMask::Stencil(m) = mask {
        context.commands.push_mask();
        context.transform_stack.push(&mask_transform);
        snapshot::stencil::draw(m, context);
        context.transform_stack.pop();
        context.commands.activate_mask();
    }

    // There are two parts to 'DisplayObject.scrollRect':
    // a scroll effect (translation), and a crop effect.
    // This scroll is implementing by applying a translation matrix
    // when we defined 'scroll_rect_matrix'.
    // The crop is implemented as a rectangular mask using the height
    // and width provided by 'scrollRect'.

    // Note that this mask is applied *in addition to* a mask defined
    // with 'DisplayObject.mask'. We will end up rendering content that
    // lies in the intersection of the scroll rect and DisplayObject.mask,
    // which is exactly the behavior that we want.
    if let Some(rect_mat) = scroll_rect_matrix {
        context.commands.push_mask();
        // The color doesn't matter, as this is a mask.
        context.commands.draw_rect(Color::WHITE, rect_mat);
        context.commands.activate_mask();
    }

    if let RenderMask::Alpha(m) = mask {
        let original_commands = std::mem::take(&mut context.commands);

        draw(context);

        let maskee_commands = std::mem::take(&mut context.commands);

        context.transform_stack.push(&mask_transform);
        let options = RenderOptions {
            skip_masks: false,
            apply_matrix: false,
            ..Default::default()
        };
        m.render_with_options(context, options);
        context.transform_stack.pop();

        let mask_commands = std::mem::replace(&mut context.commands, original_commands);

        context
            .commands
            .render_alpha_mask(maskee_commands, mask_commands);
    } else {
        draw(context);
    }

    if let Some(rect_mat) = scroll_rect_matrix {
        // Draw the rectangle again after deactivating the mask,
        // to reset the stencil buffer.
        context.commands.deactivate_mask();
        context.commands.draw_rect(Color::WHITE, rect_mat);
        context.commands.pop_mask();
    }

    if let RenderMask::Stencil(m) = mask {
        context.commands.deactivate_mask();
        context.transform_stack.push(&mask_transform);
        snapshot::stencil::draw(m, context);
        context.transform_stack.pop();
        context.commands.pop_mask();
    }

    if scroll_rect_matrix.is_some() {
        // Remove the translation that we pushed
        context.transform_stack.pop();
    }
}

#[enum_trait_object(
    #[derive(Clone, Collect, Debug, Copy)]
    #[collect(no_drop)]
    pub enum DisplayObject<'gc> {
        Stage(Stage<'gc>),
        Bitmap(Bitmap<'gc>),
        Avm1Button(Avm1Button<'gc>),
        Avm2Button(Avm2Button<'gc>),
        EditText(EditText<'gc>),
        TextLine(TextLine<'gc>),
        Graphic(Graphic<'gc>),
        MorphShape(MorphShape<'gc>),
        MovieClip(MovieClip<'gc>),
        Text(Text<'gc>),
        Video(Video<'gc>),
        LoaderDisplay(LoaderDisplay<'gc>)
    }
)]
pub trait TDisplayObject<'gc>:
    'gc + Clone + Copy + Collect<'gc> + Debug + Into<DisplayObject<'gc>>
{
    fn base(self) -> Gc<'gc, DisplayObjectBase<'gc>>;

    #[no_dynamic]
    fn as_ptr(self) -> *const DisplayObjectPtr {
        Gc::as_ptr(self.base()).cast()
    }

    /// The `SCALE_ROTATION_CACHED` flag should only be set in SWFv5+.
    /// So scaling/rotation values always have to get recalculated from the matrix in SWFv4.
    /// SWF version 0 means non-SWF content (a loaded image); since loading images requires
    /// `loadMovie` (SWFv5+) or `MovieClipLoader` (SWFv6+), this can't occur in a SWFv4 context.
    /// Therefore, loaded images are supposed to work the way SWF >= 5 movies do in this regard,
    /// but the SWF version of the MovieClips created for loaded images can't inherit their
    /// version from the loading movie - they have to be reported as -1 to ActionScript.
    #[no_dynamic]
    fn set_scale_rotation_cached(self) {
        if self.swf_version() == 0 || self.swf_version() >= 5 {
            self.base().set_scale_rotation_cached(true);
        }
    }

    fn id(self) -> CharacterId;

    #[no_dynamic]
    fn depth(self) -> Depth {
        self.base().depth()
    }

    #[no_dynamic]
    fn set_depth(self, depth: Depth) {
        self.base().set_depth(depth)
    }

    /// The untransformed inherent bounding box of this object.
    /// These bounds do **not** include child DisplayObjects.
    /// To get the bounds including children, use `bounds`, `local_bounds`, or `world_bounds`.
    ///
    /// The `mode` parameter indicates which kind of bounds to return:
    /// - `BoundsMode::Engine`: Actual visual bounds (for hit testing, rendering)
    /// - `BoundsMode::Script`: Bounds as reported by ActionScript (some objects like MorphShape
    ///   always return the start shape's bounds)
    ///
    /// Implementors must override this method.
    /// Leaf DisplayObjects should return their bounds.
    /// Composite DisplayObjects that only contain children should return `Default::default()`
    fn self_bounds(self, mode: BoundsMode) -> Rectangle<Twips>;

    /// The untransformed bounding box of this object including children.
    #[no_dynamic]
    fn bounds(self, mode: BoundsMode) -> Rectangle<Twips> {
        self.bounds_with_transform(&Matrix::default(), mode)
    }

    /// The local bounding box of this object including children, in its parent's coordinate system.
    #[no_dynamic]
    fn local_bounds(self, mode: BoundsMode) -> Rectangle<Twips> {
        self.bounds_with_transform(&self.base().matrix(), mode)
    }

    /// The world bounding box of this object including children, relative to the stage.
    ///
    /// For an object with a scroll rect, this is the area of the stage the
    /// scroll rect is visible in.
    #[no_dynamic]
    fn world_bounds(self, mode: BoundsMode) -> Rectangle<Twips> {
        // `bounds_with_transform` returns the scroll rect's size starting at
        // the origin, so we must not apply the scroll rect's own translation.
        self.bounds_with_transform(&self.local_to_global_matrix_without_own_scroll_rect(), mode)
    }

    /// The world bounding box of this object, as reported by `Transform.pixelBounds`.
    fn pixel_bounds(self, mode: BoundsMode) -> Rectangle<Twips> {
        self.world_bounds(mode)
    }

    /// Bounds used for drawing debug rects and picking objects.
    #[no_dynamic]
    fn debug_rect_bounds(self) -> Rectangle<Twips> {
        // Make the rect at least as big as highlight bounds to ensure that anything
        // interactive is also highlighted even if not included in world bounds.
        let highlight_bounds = self
            .as_interactive()
            .map(|int| int.highlight_bounds())
            .unwrap_or_default();
        self.world_bounds(BoundsMode::Engine)
            .union(&highlight_bounds)
    }

    /// Gets the bounds of this object and all children, transformed by a given matrix.
    /// This function recurses down and transforms the AABB each child before adding
    /// it to the bounding box. This gives a tighter AABB then if we simply transformed
    /// the overall AABB.
    ///
    /// The `mode` parameter indicates which kind of bounds to return.
    fn bounds_with_transform(self, matrix: &Matrix, mode: BoundsMode) -> Rectangle<Twips> {
        snapshot::bounds::measure(
            self.into(),
            *matrix,
            snapshot::bounds::Kind::Geometry(mode),
            || {
                // A scroll rect completely overrides an object's bounds,
                // and can even grow the bounding box to be larger than the actual content
                if let Some(scroll_rect) = self.scroll_rect() {
                    return *matrix
                        * Rectangle {
                            x_min: Twips::ZERO,
                            y_min: Twips::ZERO,
                            x_max: scroll_rect.width(),
                            y_max: scroll_rect.height(),
                        };
                }

                let mut bounds = *matrix * self.self_bounds(mode);

                if let Some(ctr) = self.as_container() {
                    for child in ctr.iter_render_list() {
                        snapshot::bounds::observe_child(child);
                        let matrix = *matrix * child.base().matrix();
                        bounds = bounds.union(&child.bounds_with_transform(&matrix, mode));
                    }
                }

                bounds
            },
        )
    }

    /// Gets the **render bounds** of this object and all its children.
    /// This differs from the bounds that are exposed to Flash, in two main ways:
    /// - It may be larger if filters are applied which will increase the size of what's shown
    /// - It does not respect scroll rects
    ///
    /// Uses `BoundsMode::Engine` as this is for rendering purposes.
    fn render_bounds_with_transform(
        self,
        matrix: &Matrix,
        include_own_filters: bool,
        view_matrix: &Matrix,
    ) -> Rectangle<Twips> {
        let kind = snapshot::bounds::Kind::Render {
            filters: include_own_filters,
            scale: [view_matrix.a, view_matrix.d],
        };
        snapshot::bounds::measure(self.into(), *matrix, kind, || {
            ruffle_render::profile::work(|w| w.render_bounds_nodes += 1);
            let mut bounds = *matrix * self.self_bounds(BoundsMode::Engine);

            if let Some(ctr) = self.as_container() {
                for child in ctr.iter_render_list() {
                    snapshot::bounds::observe_child(child);
                    let matrix = *matrix * child.base().matrix();
                    bounds = bounds.union(&child.render_bounds_with_transform(
                        &matrix,
                        true,
                        view_matrix,
                    ));
                }
            }

            if include_own_filters {
                for mut filter in self.filters().iter().cloned() {
                    filter.scale(view_matrix.a, view_matrix.d);
                    bounds = filter.calculate_dest_rect(bounds);
                }
            }

            bounds
        })
    }

    #[no_dynamic]
    fn place_frame(self) -> u16 {
        self.base().place_frame()
    }

    #[no_dynamic]
    fn set_place_frame(self, frame: u16) {
        self.base().set_place_frame(frame)
    }

    /// Sets the matrix of this object.
    /// This does NOT invalidate the cache, as it's often used with other operations.
    /// It is the callers responsibility to do so.
    fn set_matrix(self, matrix: Matrix) {
        self.base().set_matrix(matrix);
    }

    /// Sets the color transform of this object.
    /// This does NOT invalidate the cache, as it's often used with other operations.
    /// It is the callers responsibility to do so.
    #[no_dynamic]
    fn set_color_transform(self, color_transform: ColorTransform) {
        self.base().set_color_transform(color_transform)
    }

    /// Sets the perspective projection of this object.
    /// This invalidates any ancestors cacheAsBitmap automatically.
    fn set_perspective_projection(self, perspective_projection: Option<PerspectiveProjection>) {
        if self
            .base()
            .set_perspective_projection(perspective_projection)
            && let Some(parent) = self.parent()
        {
            // Self-transform changes are automatically handled,
            // we only want to inform ancestors to avoid unnecessary invalidations for tx/ty
            invalidate_raster(parent);
        }
    }

    /// Returns the matrix for transforming from this object's local space to global stage space,
    /// without applying the translation of this object's own scroll rect.
    #[no_dynamic]
    fn local_to_global_matrix_without_own_scroll_rect(self) -> Matrix {
        snapshot::bounds::world(self, || {
            let parent = self.parent();
            let local = self.base().matrix();
            snapshot::picking::world(parent, local, || {
                ruffle_render::profile::work(|w| w.world_matrix_builds += 1);
                let mut node = parent;
                let mut matrix = local;
                while let Some(display_object) = node {
                    // We want to transform to Stage-local coordinates,
                    // so do *not* apply the Stage's matrix
                    if display_object.as_stage().is_some() {
                        break;
                    }
                    if let Some(rect) = display_object.scroll_rect() {
                        matrix = Matrix::translate(-rect.x_min, -rect.y_min) * matrix;
                    }
                    matrix = display_object.base().matrix() * matrix;
                    node = display_object.parent();
                }
                matrix
            })
        })
    }

    /// Returns the matrix for transforming from this object's local space to global stage space.
    fn local_to_global_matrix(self) -> Matrix {
        let mut matrix = Matrix::IDENTITY;
        if let Some(rect) = self.scroll_rect() {
            matrix = Matrix::translate(-rect.x_min, -rect.y_min) * matrix;
        }
        self.local_to_global_matrix_without_own_scroll_rect() * matrix
    }

    /// Returns the matrix for transforming from global stage to this object's local space.
    /// `None` is returned if the object has zero scale.
    #[no_dynamic]
    fn global_to_local_matrix(self) -> Option<Matrix> {
        self.local_to_global_matrix().inverse()
    }

    /// Converts a local position to a global stage position
    #[no_dynamic]
    fn local_to_global(self, local: Point<Twips>) -> Point<Twips> {
        self.local_to_global_matrix() * local
    }

    /// Converts a local position on the stage to a local position on this display object
    /// Returns `None` if the object has zero scale.
    #[no_dynamic]
    fn global_to_local(self, global: Point<Twips>) -> Option<Point<Twips>> {
        self.global_to_local_matrix().map(|matrix| matrix * global)
    }

    /// Whether `global` falls inside this object's `scrollRect` viewport.
    ///
    /// No `scrollRect` means the object does not clip, so this returns `true`.
    /// A singular transform (`global_to_local` is `None`) is treated as outside.
    #[no_dynamic]
    fn global_in_scroll_rect(self, global: Point<Twips>) -> bool {
        let Some(scroll_rect) = self.scroll_rect() else {
            return true;
        };
        self.global_to_local(global)
            .is_some_and(|local| scroll_rect.contains(local))
    }

    /// Converts the mouse position on the stage to a local position on this display object.
    /// If the object has zero scale, then the stage `TWIPS_TO_PIXELS` matrix will be used.
    /// This matches Flash's behavior for `mouseX`/`mouseY` on an object with zero scale.
    #[no_dynamic]
    fn local_mouse_position(self, context: &UpdateContext<'gc>) -> Point<Twips> {
        let stage = context.stage;
        let pixel_ratio = stage.view_matrix().a;
        let virtual_to_device = Matrix::scale(pixel_ratio, pixel_ratio);

        // Get mouse pos in global device pixels
        let global_twips = *context.mouse_position;
        let global_device_twips = virtual_to_device * global_twips;
        let global_device_pixels = Matrix::TWIPS_TO_PIXELS * global_device_twips;

        // Make transformation matrix
        let local_twips_to_global_twips = self.local_to_global_matrix();
        let twips_to_device_pixels = virtual_to_device * Matrix::TWIPS_TO_PIXELS;
        let local_twips_to_global_device_pixels =
            twips_to_device_pixels * local_twips_to_global_twips;
        let global_device_pixels_to_local_twips = local_twips_to_global_device_pixels
            .inverse()
            .unwrap_or(Matrix::IDENTITY);

        // Get local mouse position in twips
        global_device_pixels_to_local_twips * global_device_pixels
    }

    /// The `x` position in pixels of this display object in local space.
    /// Returned by the `_x`/`x` ActionScript properties.
    fn x(self) -> Twips {
        self.base().x()
    }

    /// Sets the `x` position in pixels of this display object in local space.
    /// Set by the `_x`/`x` ActionScript properties.
    /// This invalidates any ancestors cacheAsBitmap automatically.
    fn set_x(self, x: Twips) {
        if self.base().set_x(x)
            && let Some(parent) = self.parent()
        {
            // Self-transform changes are automatically handled,
            // we only want to inform ancestors to avoid unnecessary invalidations for tx/ty
            invalidate_raster(parent);
        }
    }

    /// The `y` position in pixels of this display object in local space.
    /// Returned by the `_y`/`y` ActionScript properties.
    fn y(self) -> Twips {
        self.base().y()
    }

    /// Sets the `y` position in pixels of this display object in local space.
    /// Set by the `_y`/`y` ActionScript properties.
    /// This invalidates any ancestors cacheAsBitmap automatically.
    fn set_y(self, y: Twips) {
        if self.base().set_y(y)
            && let Some(parent) = self.parent()
        {
            // Self-transform changes are automatically handled,
            // we only want to inform ancestors to avoid unnecessary invalidations for tx/ty
            invalidate_raster(parent);
        }
    }

    /// Update both translation axes with one cache invalidation.
    fn set_position(self, x: Twips, y: Twips) {
        if self.base().set_position(x, y)
            && let Some(parent) = self.parent()
        {
            invalidate_raster(parent);
        }
    }

    /// The `z` position in local space.
    /// Returned by the `z` ActionScript properties.
    fn z(self) -> f64 {
        self.base().z()
    }

    /// Sets the `z` position of this display object in local space.
    /// Set by the `z` ActionScript properties.
    /// This invalidates any ancestors cacheAsBitmap automatically.
    fn set_z(self, z: f64) {
        if self.base().set_z(z)
            && let Some(parent) = self.parent()
        {
            // Self-transform changes are automatically handled,
            // we only want to inform ancestors to avoid unnecessary invalidations for tx/ty
            invalidate_raster(parent);
        }
    }

    /// The rotation in degrees this display object in local space.
    /// Returned by the `_rotation`/`rotation` ActionScript properties.
    #[no_dynamic]
    fn rotation(self) -> Degrees {
        let degrees = self.base().rotation();
        self.set_scale_rotation_cached();
        degrees
    }

    /// Sets the rotation in degrees this display object in local space.
    /// Set by the `_rotation`/`rotation` ActionScript properties.
    /// This invalidates any ancestors cacheAsBitmap automatically.
    #[no_dynamic]
    fn set_rotation(self, radians: Degrees) {
        if self.base().set_rotation(radians) {
            self.set_scale_rotation_cached();
            if let Some(parent) = self.parent() {
                // Self-transform changes are automatically handled,
                // we only want to inform ancestors to avoid unnecessary invalidations for tx/ty
                invalidate_raster(parent);
            }
        }
    }

    /// The X axis scale for this display object in local space.
    /// Returned by the `_xscale`/`scaleX` ActionScript properties.
    #[no_dynamic]
    fn scale_x(self) -> Percent {
        let percent = self.base().scale_x();
        self.set_scale_rotation_cached();
        percent
    }

    /// Sets the X axis scale for this display object in local space.
    /// Set by the `_xscale`/`scaleX` ActionScript properties.
    /// This invalidates any ancestors cacheAsBitmap automatically.
    #[no_dynamic]
    fn set_scale_x(self, value: Percent) {
        if self.base().set_scale_x(value) {
            self.set_scale_rotation_cached();
            if let Some(parent) = self.parent() {
                // Self-transform changes are automatically handled,
                // we only want to inform ancestors to avoid unnecessary invalidations for tx/ty
                invalidate_raster(parent);
            }
        }
    }

    /// The Y axis scale for this display object in local space.
    /// Returned by the `_yscale`/`scaleY` ActionScript properties.
    #[no_dynamic]
    fn scale_y(self) -> Percent {
        let percent = self.base().scale_y();
        self.set_scale_rotation_cached();
        percent
    }

    /// Sets the Y axis scale for this display object in local space.
    /// Returned by the `_yscale`/`scaleY` ActionScript properties.
    /// This invalidates any ancestors cacheAsBitmap automatically.
    #[no_dynamic]
    fn set_scale_y(self, value: Percent) {
        if self.base().set_scale_y(value) {
            self.set_scale_rotation_cached();
            if let Some(parent) = self.parent() {
                // Self-transform changes are automatically handled,
                // we only want to inform ancestors to avoid unnecessary invalidations for tx/ty
                invalidate_raster(parent);
            }
        }
    }

    /// Gets the pixel width of the AABB containing this display object in local space.
    /// Returned by the ActionScript `_width`/`width` properties.
    fn width(self) -> f64 {
        self.local_bounds(BoundsMode::Script).width().to_pixels()
    }

    /// Sets the pixel width of this display object in local space.
    /// The width is based on the AABB of the object.
    /// Set by the ActionScript `_width`/`width` properties.
    /// This does odd things on rotated clips to match the behavior of Flash.
    fn set_width(self, _context: &mut UpdateContext<'gc>, value: f64) {
        let object_bounds = self.bounds(BoundsMode::Script);
        let object_width = object_bounds.width().to_pixels();
        let object_height = object_bounds.height().to_pixels();
        let aspect_ratio = object_height / object_width;

        let (target_scale_x, target_scale_y) = if object_width != 0.0 {
            (value / object_width, value / object_height)
        } else {
            (0.0, 0.0)
        };

        // No idea about the derivation of this -- figured it out via lots of trial and error.
        // It has to do with the length of the sides A, B of an AABB enclosing the object's OBB with sides a, b:
        // A = sin(t) * a + cos(t) * b
        // B = cos(t) * a + sin(t) * b
        let prev_scale_x = self.scale_x().unit();
        let prev_scale_y = self.scale_y().unit();
        let rotation = self.rotation();
        let cos = f64::abs(f64::cos(rotation.into_radians()));
        let sin = f64::abs(f64::sin(rotation.into_radians()));
        let mut new_scale_x = aspect_ratio * (cos * target_scale_x + sin * target_scale_y)
            / ((cos + aspect_ratio * sin) * (aspect_ratio * cos + sin));
        let mut new_scale_y =
            (sin * prev_scale_x + aspect_ratio * cos * prev_scale_y) / (aspect_ratio * cos + sin);

        if !new_scale_x.is_finite() {
            new_scale_x = 0.0;
        }

        if !new_scale_y.is_finite() {
            new_scale_y = 0.0;
        }

        self.set_scale_x(Percent::from_unit(new_scale_x));
        self.set_scale_y(Percent::from_unit(new_scale_y));
    }

    /// Gets the pixel height of the AABB containing this display object in local space.
    /// Returned by the ActionScript `_height`/`height` properties.
    fn height(self) -> f64 {
        self.local_bounds(BoundsMode::Script).height().to_pixels()
    }

    /// Sets the pixel height of this display object in local space.
    /// Set by the ActionScript `_height`/`height` properties.
    /// This does odd things on rotated clips to match the behavior of Flash.
    fn set_height(self, _context: &mut UpdateContext<'gc>, value: f64) {
        let object_bounds = self.bounds(BoundsMode::Script);
        let object_width = object_bounds.width().to_pixels();
        let object_height = object_bounds.height().to_pixels();
        let aspect_ratio = object_width / object_height;

        let (target_scale_x, target_scale_y) = if object_height != 0.0 {
            (value / object_width, value / object_height)
        } else {
            (0.0, 0.0)
        };

        // No idea about the derivation of this -- figured it out via lots of trial and error.
        // It has to do with the length of the sides A, B of an AABB enclosing the object's OBB with sides a, b:
        // A = sin(t) * a + cos(t) * b
        // B = cos(t) * a + sin(t) * b
        let prev_scale_x = self.scale_x().unit();
        let prev_scale_y = self.scale_y().unit();
        let rotation = self.rotation();
        let cos = f64::abs(f64::cos(rotation.into_radians()));
        let sin = f64::abs(f64::sin(rotation.into_radians()));
        let mut new_scale_x =
            (aspect_ratio * cos * prev_scale_x + sin * prev_scale_y) / (aspect_ratio * cos + sin);
        let mut new_scale_y = aspect_ratio * (sin * target_scale_x + cos * target_scale_y)
            / ((cos + aspect_ratio * sin) * (aspect_ratio * cos + sin));

        if !new_scale_x.is_finite() {
            new_scale_x = 0.0;
        }

        if !new_scale_y.is_finite() {
            new_scale_y = 0.0;
        }

        self.set_scale_x(Percent::from_unit(new_scale_x));
        self.set_scale_y(Percent::from_unit(new_scale_y));
    }

    #[no_dynamic]
    fn ratio(self) -> u16 {
        self.base().ratio.get()
    }

    #[no_dynamic]
    fn set_ratio(self, context: &mut UpdateContext<'gc>, ratio: u16) {
        self.base().ratio.set(ratio);
        self.invalidate_cached_bitmap();
        self.on_ratio_changed(context, ratio);
    }

    fn on_ratio_changed(self, _context: &mut UpdateContext<'gc>, _new_ratio: u16) {}

    /// The opacity of this display object.
    /// 1 is fully opaque.
    /// Returned by the `_alpha`/`alpha` ActionScript properties.
    #[no_dynamic]
    fn alpha(self) -> f64 {
        self.base().alpha()
    }

    /// Sets the opacity of this display object.
    /// 1 is fully opaque.
    /// Set by the `_alpha`/`alpha` ActionScript properties.
    /// This invalidates any cacheAsBitmap automatically.
    #[no_dynamic]
    fn set_alpha(self, value: f64) {
        if self.base().set_alpha(value)
            && let Some(parent) = self.parent()
        {
            // Self-transform changes are automatically handled
            invalidate_raster(parent);
        }
    }

    #[no_dynamic]
    fn name(self) -> Option<AvmString<'gc>> {
        self.base().name()
    }

    #[no_dynamic]
    fn set_name(self, mc: &Mutation<'gc>, name: AvmString<'gc>) {
        DisplayObjectBase::set_name(Gc::write(mc, self.base()), name)
    }

    fn filters(self) -> Ref<'gc, [Filter]> {
        Gc::as_ref(self.base()).filters()
    }

    fn set_filters(self, filters: Box<[Filter]>) {
        if self.base().set_filters(filters) {
            self.invalidate_cached_bitmap();
        }
    }

    /// Returns the dot-syntax path to this display object, e.g. `_level0.foo.clip`
    #[no_dynamic]
    fn path(self) -> WString {
        if let Some(parent) = self.avm1_parent() {
            let mut path = parent.path();
            path.push_byte(b'.');
            if let Some(name) = self.name() {
                path.push_str(&name);
            }
            path
        } else {
            WString::from_utf8_owned(format!("_level{}", self.depth()))
        }
    }

    /// Returns the Flash 4 slash-syntax path to this display object, e.g. `/foo/clip`.
    /// Returned by the `_target` property in AVM1.
    #[no_dynamic]
    fn slash_path(self) -> WString {
        fn build_slash_path(object: DisplayObject<'_>) -> WString {
            if let Some(parent) = object.avm1_parent() {
                let mut path = build_slash_path(parent);
                path.push_byte(b'/');
                if let Some(name) = object.name() {
                    path.push_str(&name);
                }
                path
            } else {
                let level = object.depth();
                if level == 0 {
                    // _level0 does not append its name in slash syntax.
                    WString::new()
                } else {
                    // Other levels do append their name.
                    WString::from_utf8_owned(format!("_level{level}"))
                }
            }
        }

        if self.avm1_parent().is_some() {
            build_slash_path(self)
        } else {
            // _target of _level0 should just be '/'.
            WString::from_unit(b'/'.into())
        }
    }

    #[no_dynamic]
    fn clip_depth(self) -> Depth {
        self.base().clip_depth()
    }

    #[no_dynamic]
    fn set_clip_depth(self, depth: Depth) {
        self.base().set_clip_depth(depth);
    }

    /// Retrieve the parent of this display object.
    ///
    /// This version of the function merely exposes the display object parent,
    /// without any further filtering.
    #[no_dynamic]
    fn parent(self) -> Option<DisplayObject<'gc>> {
        self.base().parent()
    }

    /// Set the parent of this display object.
    #[no_dynamic]
    fn set_parent(self, context: &mut UpdateContext<'gc>, parent: Option<DisplayObject<'gc>>) {
        if parent.is_none() {
            self.clear_render_snapshots();
        }
        let had_parent = self.parent().is_some();
        if let Some(old_parent) = self.parent() {
            old_parent.invalidate_construction();
        }
        if let Some(new_parent) = parent {
            new_parent.invalidate_construction();
        }
        let write = Gc::write(context.gc(), self.base());
        DisplayObjectBase::set_parent_ignoring_orphan_list(write, parent);
        let parent_removed = had_parent && parent.is_none();

        if parent_removed {
            if let Some(int) = self.as_interactive() {
                int.drop_focus(context);
            }

            self.on_parent_removed(context);
        }
    }

    /// This method is called when the parent is removed.
    /// It may be overwritten to inject some implementation-specific behavior.
    fn on_parent_removed(self, _context: &mut UpdateContext<'gc>) {}

    /// Retrieve the parent of this display object.
    ///
    /// This version of the function implements the concept of parenthood as
    /// seen in AVM1. Notably, it disallows access to the `Stage` and to
    /// non-AVM1 DisplayObjects; for an unfiltered concept of parent,
    /// use the `parent` method.
    #[no_dynamic]
    fn avm1_parent(self) -> Option<DisplayObject<'gc>> {
        self.parent()
            .filter(|p| p.as_stage().is_none())
            .filter(|p| !p.movie().is_action_script_3())
    }

    /// Retrieve the parent of this display object.
    ///
    /// This version of the function implements the concept of parenthood as
    /// seen in AVM2. Notably, it disallows access to non-container parents.
    #[no_dynamic]
    fn avm2_parent(self) -> Option<DisplayObject<'gc>> {
        self.parent().filter(|p| p.as_container().is_some())
    }

    #[no_dynamic]
    fn masker(self) -> Option<DisplayObject<'gc>> {
        self.base().masker()
    }

    #[no_dynamic]
    fn set_masker(
        self,
        mc: &Mutation<'gc>,
        node: Option<DisplayObject<'gc>>,
        remove_old_link: bool,
    ) {
        if remove_old_link {
            let old_masker = self.base().masker();
            if let Some(old_masker) = old_masker {
                old_masker.set_maskee(mc, None, false);
            }
            if let Some(parent) = self.parent() {
                // Masks are natively handled by cacheAsBitmap - don't invalidate self, only parents
                parent.invalidate_cached_bitmap();
            }
        }
        DisplayObjectBase::set_masker(Gc::write(mc, self.base()), node);
    }

    #[no_dynamic]
    fn maskee(self) -> Option<DisplayObject<'gc>> {
        self.base().maskee()
    }

    #[no_dynamic]
    fn set_maskee(
        self,
        mc: &Mutation<'gc>,
        node: Option<DisplayObject<'gc>>,
        remove_old_link: bool,
    ) {
        if remove_old_link {
            let old_maskee = self.base().maskee();
            if let Some(old_maskee) = old_maskee {
                old_maskee.set_masker(mc, None, false);
            }
            self.invalidate_cached_bitmap();
        }
        DisplayObjectBase::set_maskee(Gc::write(mc, self.base()), node);
    }

    #[no_dynamic]
    fn get_render_mask(self) -> RenderMask<'gc> {
        match self.masker() {
            None => RenderMask::None,
            Some(mask) if self.is_bitmap_cached() && mask.is_bitmap_cached() => {
                RenderMask::Alpha(mask)
            }
            Some(mask) => RenderMask::Stencil(mask),
        }
    }

    /// High level method for setting the mask. Sets both masker and maskee.
    ///
    /// Equivalent to setting the mask from AVM.
    #[no_dynamic]
    fn set_mask(self, mask: Option<DisplayObject<'gc>>, mc: &Mutation<'gc>) {
        self.set_clip_depth(0);
        self.set_masker(mc, mask, true);
        if let Some(mask) = mask {
            mask.set_clip_depth(0);
            mask.set_maskee(mc, Some(self), true);
        }
    }

    #[no_dynamic]
    fn scroll_rect(self) -> Option<Rectangle<Twips>> {
        let base = self.base();
        if !base.contains_flag(DisplayObjectFlags::RENDERED_SCROLL_RECT) {
            return None;
        }
        base.geometry
            .get()
            .map(|geometry| geometry.scroll_rect.get())
    }

    #[no_dynamic]
    fn next_scroll_rect(self) -> Rectangle<Twips> {
        self.base()
            .geometry
            .get()
            .map_or_else(Rectangle::default, |geometry| {
                geometry.next_scroll_rect.get()
            })
    }

    #[no_dynamic]
    fn set_next_scroll_rect(self, rectangle: Rectangle<Twips>) {
        self.base().invalidate_render();
        if let Some(geometry) = self
            .base()
            .geometry_for_write(rectangle != Rectangle::default())
        {
            geometry.next_scroll_rect.set(rectangle);
        }

        // Scroll rect is natively handled by cacheAsBitmap - don't invalidate self, only parents
        if let Some(parent) = self.parent() {
            parent.invalidate_cached_bitmap();
        }
    }

    #[no_dynamic]
    fn scaling_grid(self) -> Rectangle<Twips> {
        self.base().scaling_grid()
    }

    #[no_dynamic]
    fn set_scaling_grid(self, rect: Rectangle<Twips>) {
        self.base().invalidate_render();
        if let Some(geometry) = self.base().geometry_for_write(rect != Rectangle::default()) {
            geometry.scaling_grid.set(rect);
        }
    }

    #[no_dynamic]
    /// Whether this object has been removed. Only applies to AVM1.
    fn avm1_removed(self) -> bool {
        self.base().avm1_removed()
    }

    #[no_dynamic]
    // Sets whether this object has been removed. Only applies to AVM1
    fn set_avm1_removed(self, value: bool) {
        self.base().set_avm1_removed(value)
    }

    #[no_dynamic]
    /// Is this object waiting to be removed on the start of the next frame
    fn avm1_pending_removal(self) -> bool {
        self.base().avm1_pending_removal()
    }

    #[no_dynamic]
    fn set_avm1_pending_removal(self, value: bool) {
        self.base().set_avm1_pending_removal(value)
    }

    /// Whether this display object is visible.
    /// Invisible objects are not rendered, but otherwise continue to exist normally.
    /// Returned by the `_visible`/`visible` ActionScript properties.
    #[no_dynamic]
    fn visible(self) -> bool {
        self.base().visible()
    }

    /// Sets whether this display object will be visible.
    /// Invisible objects are not rendered, but otherwise continue to exist normally.
    /// Returned by the `_visible`/`visible` ActionScript properties.
    #[no_dynamic]
    fn set_visible(self, context: &mut UpdateContext<'gc>, value: bool) {
        if self.base().set_visible(value)
            && let Some(parent) = self.parent()
        {
            // We don't need to invalidate ourselves, we're just toggling if the bitmap is rendered.
            invalidate_raster(parent);
        }

        if !value && let Some(int) = self.as_interactive() {
            // The focus is dropped when it's made invisible.
            int.drop_focus(context);
        }
    }

    #[no_dynamic]
    fn meta_data(self) -> Option<Avm2Object<'gc>> {
        self.base().meta_data()
    }

    #[no_dynamic]
    fn set_meta_data(self, mc: &Mutation<'gc>, value: Avm2Object<'gc>) {
        DisplayObjectBase::set_meta_data(Gc::write(mc, self.base()), value);
    }

    /// The blend mode used when rendering this display object.
    /// Values other than the default `BlendMode::Normal` implicitly cause cache-as-bitmap behavior.
    #[no_dynamic]
    fn blend_mode(self) -> ExtendedBlendMode {
        self.base().blend_mode()
    }

    /// Sets the blend mode used when rendering this display object.
    /// Values other than the default `BlendMode::Normal` implicitly cause cache-as-bitmap behavior.
    #[no_dynamic]
    fn set_blend_mode(self, value: ExtendedBlendMode) {
        if self.base().set_blend_mode(value)
            && let Some(parent) = self.parent()
        {
            // We don't need to invalidate ourselves, we're just toggling how the bitmap is rendered.

            // Note that Flash does not always invalidate on changing the blend mode;
            // but that's a bug we don't need to copy :)
            parent.invalidate_cached_bitmap();
        }
    }

    #[no_dynamic]
    fn blend_shader(self) -> Option<PixelBenderShaderHandle> {
        self.base().blend_shader()
    }

    #[no_dynamic]
    fn set_blend_shader(self, value: Option<PixelBenderShaderHandle>) {
        let changed = self.base().set_blend_shader(value);
        self.set_blend_mode(ExtendedBlendMode::Shader);
        if changed {
            self.base().invalidate_render();
            if let Some(parent) = self.parent() {
                parent.invalidate_cached_bitmap();
            }
        }
    }

    #[no_dynamic]
    /// The opaque background color of this display object.
    fn opaque_background(self) -> Option<Color> {
        self.base().opaque_background()
    }

    /// Sets the opaque background color of this display object.
    /// The bounding box of the display object will be filled with the given color. This also
    /// triggers cache-as-bitmap behavior. Only solid backgrounds are supported; the alpha channel
    /// is ignored.
    #[no_dynamic]
    fn set_opaque_background(self, value: Option<Color>) {
        if self.base().set_opaque_background(value) {
            self.invalidate_cached_bitmap();
        }
    }

    /// Whether this display object represents the root of loaded content.
    #[no_dynamic]
    fn is_root(self) -> bool {
        self.base().is_root()
    }

    /// Sets whether this display object represents the root of loaded content.
    #[no_dynamic]
    fn set_is_root(self, value: bool) {
        self.base().set_is_root(value);
    }

    /// The sound transform for sounds played inside this display object.
    #[no_dynamic]
    fn set_sound_transform(
        self,
        context: &mut UpdateContext<'gc>,
        sound_transform: SoundTransform,
    ) {
        self.base().set_sound_transform(sound_transform);
        context.set_sound_transforms_dirty();
    }

    /// Whether this display object is used as the _root of itself and its children.
    /// Returned by the `_lockroot` ActionScript property.
    #[no_dynamic]
    fn lock_root(self) -> bool {
        self.base().lock_root()
    }

    /// Sets whether this display object is used as the _root of itself and its children.
    /// Returned by the `_lockroot` ActionScript property.
    #[no_dynamic]
    fn set_lock_root(self, value: bool) {
        self.base().set_lock_root(value);
    }

    /// Whether this display object has been transformed by ActionScript.
    /// When this flag is set, changes from SWF `PlaceObject` tags are ignored.
    #[no_dynamic]
    fn transformed_by_script(self) -> bool {
        self.base().transformed_by_script()
    }

    /// Sets whether this display object has been transformed by ActionScript.
    /// When this flag is set, changes from SWF `PlaceObject` tags are ignored.
    #[no_dynamic]
    fn set_transformed_by_script(self, value: bool) {
        self.base().set_transformed_by_script(value)
    }

    /// Whether this display object prefers to be cached into a bitmap rendering.
    /// This is the PlaceObject `cacheAsBitmap` flag - and may be overridden if filters are applied.
    /// Consider `is_bitmap_cached` for if a bitmap cache is actually in use.
    #[no_dynamic]
    fn is_bitmap_cached_preference(self) -> bool {
        self.base().is_bitmap_cached_preference()
    }

    /// Whether this display object is using a bitmap cache, whether by preference or necessity.
    #[no_dynamic]
    fn is_bitmap_cached(self) -> bool {
        self.base()
            .contains_flag(DisplayObjectFlags::BITMAP_CACHE_ENABLED)
    }

    /// Explicitly sets the preference of this display object to be cached into a bitmap rendering.
    /// Note that the object will still be bitmap cached if a filter is active.
    #[no_dynamic]
    fn set_bitmap_cached_preference(self, value: bool) {
        self.base().set_bitmap_cached_preference(value)
    }

    /// Whether this display object has a scroll rectangle applied.
    #[no_dynamic]
    fn has_scroll_rect(self) -> bool {
        self.base().has_scroll_rect()
    }

    /// Sets whether this display object has a scroll rectangle applied.
    #[no_dynamic]
    fn set_has_scroll_rect(self, value: bool) {
        self.base().set_has_scroll_rect(value)
    }

    /// Whether this display object has been created by ActionScript 1/2.
    #[no_dynamic]
    fn placed_by_avm1_script(self) -> bool {
        self.base().placed_by_avm1_script()
    }

    /// Sets whether this display object has been created by ActionScript 1/2.
    #[no_dynamic]
    fn set_placed_by_avm1_script(self, value: bool) {
        self.base().set_placed_by_avm1_script(value);
    }

    /// Whether this display object has been created by ActionScript 3.
    /// When this flag is set, changes from SWF `RemoveObject` tags are
    /// ignored.
    #[no_dynamic]
    fn placed_by_avm2_script(self) -> bool {
        self.base().placed_by_avm2_script()
    }

    /// When this flag is set, changes from SWF `RemoveObject` tags are
    /// ignored.
    #[no_dynamic]
    fn set_placed_by_avm2_script(self, value: bool) {
        self.base().set_placed_by_avm2_script(value)
    }

    /// Whether this display object is being removed by `removeChild`,
    /// `removeChildAt` or `removeChildren`.
    #[no_dynamic]
    fn being_removed_by_avm2(self) -> bool {
        self.base().being_removed_by_avm2()
    }

    #[no_dynamic]
    fn set_being_removed_by_avm2(self, value: bool) {
        self.base().set_being_removed_by_avm2(value)
    }

    #[no_dynamic]
    fn manual_frame_construct(&self) -> bool {
        self.base().manual_frame_construct()
    }

    /// When this flag is set, the object will not be instantiated in-line with
    /// normal frame construction by `MovieClip::construct_frame`.
    #[no_dynamic]
    fn set_manual_frame_construct(&self, value: bool) {
        (*self).invalidate_construction();
        self.base().set_manual_frame_construct(value);
    }

    /// Whether this display object has been instantiated by the timeline.
    /// When this flag is set, attempts to change the object's name from AVM2
    /// throw an exception.
    #[no_dynamic]
    fn instantiated_by_timeline(self) -> bool {
        self.base().instantiated_by_timeline()
    }

    /// Sets whether this display object has been instantiated by the timeline.
    /// When this flag is set, attempts to change the object's name from AVM2
    /// throw an exception.
    #[no_dynamic]
    fn set_instantiated_by_timeline(self, value: bool) {
        self.base().set_instantiated_by_timeline(value);
    }

    /// Whether this display object was placed by a SWF tag with an explicit
    /// name.
    ///
    /// When this flag is set, the object will attempt to set a dynamic property
    /// on the parent with the same name as itself.
    #[no_dynamic]
    fn has_explicit_name(self) -> bool {
        self.base().has_explicit_name()
    }

    /// Sets whether this display object was placed by a SWF tag with an
    /// explicit name.
    ///
    /// When this flag is set, the object will attempt to set a dynamic property
    /// on the parent with the same name as itself.
    #[no_dynamic]
    fn set_has_explicit_name(self, value: bool) {
        self.base().set_has_explicit_name(value);
    }
    fn state(&self) -> Option<ButtonState> {
        None
    }

    fn set_state(self, _context: &mut UpdateContext<'gc>, _state: ButtonState) {}

    /// Invalidate construction state through the real parent chain. This must
    /// also run outside optimized scopes (loader completions can mutate a tree
    /// between frames). A MovieClip dirty in every cache already keeps its
    /// ancestors dirty.
    #[no_dynamic]
    fn invalidate_construction(self) {
        #[cfg(feature = "lifecycle_counts")]
        ruffle_render::profile::lifecycle::add(
            ruffle_render::profile::lifecycle::Count::Invalidations,
            1,
        );
        CONSTRUCTION_REVISION.set(CONSTRUCTION_REVISION.get().wrapping_add(1));
        let mut current: DisplayObject<'gc> = self;
        loop {
            #[cfg(feature = "lifecycle_counts")]
            ruffle_render::profile::lifecycle::add(
                ruffle_render::profile::lifecycle::Count::InvalidatedAncestors,
                1,
            );
            let was_clean = current.base().construction_clean();
            let was_idle = current.base().enter_frame_idle();
            let scripts_were_idle = current.base().frame_scripts_idle();
            current.base().set_construction_clean(false);
            if current.as_movie_clip().is_some() && !was_clean && !was_idle && !scripts_were_idle {
                break;
            }
            let Some(parent) = current.parent() else {
                break;
            };
            current = parent;
        }
    }

    /// Whether another construct_frame visit is a no-op until invalidation.
    /// Loaders remain boundaries; the button candidate proves all hidden states.
    #[no_dynamic]
    fn construction_is_settled(self) -> bool {
        match self {
            DisplayObject::MovieClip(clip) => {
                clip.base().construction_clean() && clip.button_cache_valid()
            }
            DisplayObject::Bitmap(_)
            | DisplayObject::TextLine(_)
            | DisplayObject::Avm1Button(_) => true,
            DisplayObject::Graphic(_)
            | DisplayObject::MorphShape(_)
            | DisplayObject::EditText(_)
            | DisplayObject::Text(_)
            | DisplayObject::Video(_) => self.object2().is_some(),
            DisplayObject::Avm2Button(button) => button.construction_is_idle(),
            DisplayObject::Stage(_) | DisplayObject::LoaderDisplay(_) => false,
        }
    }

    /// Whether enter_frame has no work until the construction state is invalidated.
    /// Loader and button internals stay conservative traversal boundaries.
    #[no_dynamic]
    fn enter_frame_is_idle(self) -> bool {
        match self {
            DisplayObject::MovieClip(clip) => {
                clip.base().enter_frame_idle() && clip.button_cache_valid()
            }
            DisplayObject::Avm2Button(button) => button.enter_frame_is_idle(),
            DisplayObject::Stage(_) | DisplayObject::LoaderDisplay(_) => false,
            DisplayObject::Bitmap(_)
            | DisplayObject::Graphic(_)
            | DisplayObject::MorphShape(_)
            | DisplayObject::EditText(_)
            | DisplayObject::Text(_)
            | DisplayObject::TextLine(_)
            | DisplayObject::Video(_)
            | DisplayObject::Avm1Button(_) => true,
        }
    }

    /// Whether a frame-script walk is a no-op until lifecycle invalidation.
    /// Hidden button states and loader contents remain traversal boundaries.
    #[no_dynamic]
    fn frame_scripts_are_idle(self) -> bool {
        match self {
            DisplayObject::MovieClip(clip) => {
                clip.base().frame_scripts_idle() && clip.button_cache_valid()
            }
            DisplayObject::Avm2Button(button) => button.scripts_are_idle(),
            DisplayObject::Stage(_) | DisplayObject::LoaderDisplay(_) => false,
            DisplayObject::Bitmap(_)
            | DisplayObject::Graphic(_)
            | DisplayObject::MorphShape(_)
            | DisplayObject::EditText(_)
            | DisplayObject::Text(_)
            | DisplayObject::TextLine(_)
            | DisplayObject::Video(_)
            | DisplayObject::Avm1Button(_) => true,
        }
    }

    /// Run any start-of-frame actions for this display object.
    ///
    /// When fired on `Stage`, this also emits the AVM2 `enterFrame` broadcast.
    fn enter_frame(self, _context: &mut UpdateContext<'gc>) {}

    /// Construct all display objects that the timeline indicates should exist
    /// this frame, and their children.
    ///
    /// This function should ensure the following, from the point of view of
    /// downstream VMs:
    ///
    /// 1. That the object itself has been allocated, if not constructed
    /// 2. That newly created children have been instantiated and are present
    ///    as properties on the class
    fn construct_frame(self, _context: &mut UpdateContext<'gc>) {}

    /// To be called when an AVM2 display object has finished being constructed.
    ///
    /// This function must be called once and ONLY once, after the object's
    /// AVM2 side has been constructed. Typically, this is in construct_frame,
    /// unless your object needs to construct itself earlier or later. When
    /// this function is called on the child, it will fire its add events and,
    /// if possible, set a named property on the parent matching the name of
    /// the object.
    ///
    /// This still needs to be called for objects placed by AVM2, since we
    /// need to stop the underlying MovieClip if the constructed class
    /// does not extend MovieClip.
    ///
    /// Since we construct AVM2 display objects after they are allocated and
    /// placed on the render list, these steps have to be done by the child
    /// object to signal to its parent that it was added.
    #[no_dynamic]
    #[inline(never)]
    fn on_construction_complete(self, context: &mut UpdateContext<'gc>) {
        let placed_by_avm2_script = self.placed_by_avm2_script();
        self.fire_added_events(context);
        // Check `self.placed_by_avm2_script()` before we fire events, since those
        // events might `placed_by_avm2_script`
        if !placed_by_avm2_script {
            self.set_on_parent_field(context);
        }

        if let Some(movie) = self.as_movie_clip() {
            let obj = movie
                .object2()
                .expect("MovieClip object should have been constructed");
            let movieclip_class = context.avm2.classes().movieclip.inner_class_definition();
            // It's possible to have a DefineSprite tag with multiple frames, but have
            // the corresponding `SymbolClass` *not* extend `MovieClip` (e.g. extending `Sprite` directly.)
            // When this occurs, Flash Player will run the first frame, and immediately stop.
            // However, Flash Player runs frames for the root movie clip, even if it doesn't extend `MovieClip`.
            if !obj.is_of_type(movieclip_class) && !movie.is_root() {
                movie.stop(context);
            }
            movie.set_initialized();
        }
    }

    #[no_dynamic]
    fn fire_added_events(self, context: &mut UpdateContext<'gc>) {
        if !self.placed_by_avm2_script() {
            // Since we construct AVM2 display objects after they are
            // allocated and placed on the render list, we have to emit all
            // events after this point.
            //
            // Children added to buttons by the timeline do not emit events.
            if self.parent().and_then(|p| p.as_avm2_button()).is_none() {
                dispatch_added_event_only(self, context);
                if self.avm2_stage(context).is_some() {
                    dispatch_added_to_stage_event_only(self, context);
                }
            }
        }
    }

    #[no_dynamic]
    fn set_on_parent_field(self, context: &mut UpdateContext<'gc>) {
        if self.has_explicit_name()
            && let Some(parent) = self.parent().and_then(|p| p.object2())
        {
            let parent = Avm2Value::from(parent);

            if let Some(child) = self.object2()
                && let Some(name) = self.name()
            {
                let domain = context
                    .library
                    .library_for_movie(self.movie(), context.gc_context)
                    .unwrap()
                    .avm2_domain();

                let mut activation = Avm2Activation::from_domain(context, domain);
                let multiname = Avm2Multiname::new(activation.avm2().find_public_namespace(), name);
                let set_result = parent.init_property(&multiname, child.into(), &mut activation);

                if let Err(err) = set_result {
                    Avm2::uncaught_error(
                        &mut activation,
                        Some(self),
                        err,
                        &format!("Error setting AVM2 child named \"{}\"", name),
                    );
                }
            }
        }
    }

    /// Run any frame scripts (if they exist and this object needs to run them).
    fn run_frame_scripts(self, context: &mut UpdateContext<'gc>) {
        if let Some(container) = self.as_container() {
            for child in container.iter_render_list() {
                child.run_frame_scripts(context);
            }
        }
    }

    /// Called before the child is about to be rendered.
    /// Note that this happens even if the child is invisible
    /// (as long as the child is still on a render list)
    #[no_dynamic]
    fn pre_render(self, _context: &mut RenderContext<'_, 'gc>) {
        let this = self.base();
        // Invisible children also participate in a parent's recorded block.
        this.snapshots.visited();
        this.clear_invalidate_flag();
        if this.commit_scroll_rect() {
            // AS observes the previous scroll until pre_render commits the new one.
            this.snapshots.changed(snapshot::Change::TRANSFORM);
            let mut current: Option<DisplayObject<'gc>> = Some(self);
            while let Some(object) = current {
                if !object.base().snapshots.invalidate_bounds() {
                    break;
                }
                current = object.parent();
            }
        }
    }

    fn render_self(self, _context: &mut RenderContext<'_, 'gc>) {}

    #[no_dynamic]
    fn render(self, context: &mut RenderContext<'_, 'gc>) {
        self.render_with_options(context, Default::default())
    }

    fn render_with_options(self, context: &mut RenderContext<'_, 'gc>, options: RenderOptions) {
        render_base(self.into(), context, options)
    }

    #[cfg(not(feature = "avm_debug"))]
    #[no_dynamic]
    fn display_render_tree(self, _depth: usize) {}

    #[cfg(feature = "avm_debug")]
    #[no_dynamic]
    fn display_render_tree(self, depth: usize) {
        let mut self_str = &*format!("{self:?}");
        if let Some(end_char) = self_str.find(|c: char| !c.is_ascii_alphanumeric()) {
            self_str = &self_str[..end_char];
        }

        let bounds = self.world_bounds(BoundsMode::Engine);

        let mut classname = "".to_string();
        if let Some(o) = self.object2() {
            classname = format!("{:?}", o.base().class_name());
        }

        println!(
            "{} rel({},{}) abs({},{}) {} {} {} id={} depth={}",
            " ".repeat(depth),
            self.x(),
            self.y(),
            bounds.x_min.to_pixels(),
            bounds.y_min.to_pixels(),
            classname,
            self.name().map(|s| s.to_string()).unwrap_or_default(),
            self_str,
            self.id(),
            depth
        );

        if let Some(ctr) = self.as_container() {
            ctr.recurse_render_tree(depth + 1);
        }
    }

    fn avm1_unload(self, context: &mut UpdateContext<'gc>) {
        self.base().snapshots.clear();
        // Unload children.
        if let Some(ctr) = self.as_container() {
            for child in ctr.iter_render_list() {
                child.avm1_unload(context);
            }
        }

        if let Some(node) = self.maskee() {
            node.set_masker(context.gc(), None, true);
        } else if let Some(node) = self.masker() {
            node.set_maskee(context.gc(), None, true);
        }

        // Unregister any text field variable bindings, and replace them on the unbound list.
        Avm1TextFieldBinding::unregister_bindings(self.into(), context);

        self.set_avm1_removed(true);
    }

    fn avm1_text_field_bindings(&self) -> Option<Ref<'_, [Avm1TextFieldBinding<'gc>]>> {
        None
    }

    fn avm1_text_field_bindings_mut(
        &self,
        _mc: &Mutation<'gc>,
    ) -> Option<RefMut<'_, Vec<Avm1TextFieldBinding<'gc>>>> {
        None
    }

    #[no_dynamic]
    fn apply_place_object(self, context: &mut UpdateContext<'gc>, place_object: &swf::PlaceObject) {
        // PlaceObject tags only apply if this object has not been dynamically moved by AS code.
        if !self.transformed_by_script() {
            // A replace can change a symbol's geometry without changing its transform.
            // Keep the original invalidation for mixed-property timeline tags as well.
            let check_same = (context.skip_redundant_place_notifications
                || ruffle_render::profile::enabled())
                && place_object.action == swf::PlaceObjectAction::Modify
                && place_object.ratio.is_none()
                && place_object.is_bitmap_cached.is_none()
                && place_object.blend_mode.is_none()
                && place_object.is_visible.is_none()
                && place_object.background_color.is_none()
                && place_object.filters.is_none();
            if let Some(matrix) = place_object.matrix {
                let matrix = matrix.into();
                // EditText also invalidates its raster in set_matrix. Its own
                // once-per-frame flag can stop that walk before a clean parent.
                let same = check_same
                    && !matches!(self.into(), DisplayObject::EditText(_))
                    && self.base().matrix() == matrix;
                self.set_matrix(matrix);
                if let Some(parent) = self.parent() {
                    invalidate_placement_parent(
                        parent,
                        same,
                        snapshot::Change::TRANSFORM,
                        context.skip_redundant_place_notifications,
                    );
                }
            }
            if let Some(color_transform) = &place_object.color_transform {
                let same = check_same && self.base().color_transform() == *color_transform;
                self.set_color_transform(*color_transform);
                if let Some(parent) = self.parent() {
                    invalidate_placement_parent(
                        parent,
                        same,
                        snapshot::Change::COLOR,
                        context.skip_redundant_place_notifications,
                    );
                }
            }
            if let Some(ratio) = place_object.ratio {
                self.set_ratio(context, ratio);
            }
            if let Some(is_bitmap_cached) = place_object.is_bitmap_cached {
                self.set_bitmap_cached_preference(is_bitmap_cached);
            }
            if let Some(blend_mode) = place_object.blend_mode {
                self.set_blend_mode(blend_mode.into());
            }
            if self.swf_version() >= 11 {
                if let Some(visible) = place_object.is_visible {
                    self.set_visible(context, visible);
                }
                if let Some(mut color) = place_object.background_color {
                    let color = if color.a > 0 {
                        // Force opaque background to have no transpranecy.
                        color.a = 255;
                        Some(color)
                    } else {
                        None
                    };
                    self.set_opaque_background(color);
                }
            }
            if let Some(filters) = &place_object.filters {
                self.set_filters(filters.iter().map(Filter::from).collect());
            }
            // Purposely omitted properties:
            // name, clip_depth, clip_actions
            // These properties are only set on initial placement in `MovieClip::instantiate_child`
            // and can not be modified by subsequent PlaceObject tags.
        }
    }

    /// Called when this object should be replaced by a PlaceObject tag.
    fn replace_with(self, _context: &mut UpdateContext<'gc>, _id: CharacterId) {
        // Noop for most symbols; only shapes can replace their innards with another Graphic.
    }

    fn object1(self) -> Option<Avm1Object<'gc>>;

    #[no_dynamic]
    fn object1_or_undef(self) -> Avm1Value<'gc> {
        self.object1()
            .map(|o| o.into())
            .unwrap_or(Avm1Value::Undefined)
    }

    #[no_dynamic]
    fn object1_or_null(self) -> Avm1Value<'gc> {
        self.object1().map(|o| o.into()).unwrap_or(Avm1Value::Null)
    }

    /// Equivalent to `self.object1_or_undef().coerce_to_object_or_bare()`, but avoids
    /// the need for an activation.
    ///
    /// [MOULINS]: Like `coerce_to_object_bare`, I suspect that usages of this method
    /// are incorrect,
    #[no_dynamic]
    fn object1_or_bare(self, mc: &Mutation<'gc>) -> Avm1Object<'gc> {
        self.object1()
            .unwrap_or_else(|| Avm1Object::new_without_proto(mc))
    }

    fn object2(self) -> Option<Avm2StageObject<'gc>>;

    fn set_object2(self, _context: &mut UpdateContext<'gc>, _to: Avm2StageObject<'gc>) {}

    #[no_dynamic]
    fn object2_or_null(self) -> Avm2Value<'gc> {
        self.object2().map(|o| o.into()).unwrap_or(Avm2Value::Null)
    }

    /// Tests if a given stage position point intersects with the world bounds of this object.
    #[no_dynamic]
    fn hit_test_bounds(self, point: Point<Twips>) -> bool {
        self.world_bounds(BoundsMode::Engine).contains(point)
    }

    /// Tests if a given object's world bounds intersects with the world bounds
    /// of this object.
    #[no_dynamic]
    fn hit_test_object(self, other: DisplayObject<'gc>) -> bool {
        // This is only used in ActionScript so it gets a BoundsMode::Script.
        self.world_bounds(BoundsMode::Script)
            .intersects(&other.world_bounds(BoundsMode::Script))
    }

    /// Tests if a given stage position point intersects within this object, considering the art.
    fn hit_test_shape(
        self,
        _context: &mut UpdateContext<'gc>,
        point: Point<Twips>,
        options: HitTestOptions,
    ) -> bool {
        // Default to using bounding box.
        (!options.contains(HitTestOptions::SKIP_INVISIBLE) || self.visible())
            && self.hit_test_bounds(point)
    }

    fn post_instantiation(
        self,
        _context: &mut UpdateContext<'gc>,
        _init_object: Option<Avm1Object<'gc>>,
        _instantiated_by: Instantiator,
        _run_frame: bool,
    ) {
        // Noop.
    }

    /// Return the version of the SWF that created this movie clip.
    fn swf_version(self) -> u8 {
        self.movie().version()
    }

    /// Return the SWF that defines this display object.
    fn movie(self) -> SwfMovie<'gc>;

    fn loader_info(self) -> Option<LoaderInfoObject<'gc>> {
        None
    }

    /// Whether this object can be used as a mask.
    /// If this returns false and this object is used as a mask, the mask will not be applied.
    /// This is used by movie clips to disable the mask when there are no children, for example.
    fn allow_as_mask(self) -> bool {
        true
    }

    /// Obtain the top-most non-Stage parent of the display tree hierarchy.
    ///
    /// This function implements the AVM1 concept of root clips. For the AVM2
    /// version, see `avm2_root`.
    #[no_dynamic]
    fn avm1_root(self) -> DisplayObject<'gc> {
        let mut root = self;
        loop {
            if root.lock_root() {
                break;
            }
            if let Some(parent) = root.avm1_parent() {
                if !parent.movie().is_action_script_3() {
                    root = parent;
                } else {
                    // We've traversed upwards into a loader AVM2 movie, so break.
                    break;
                }
            } else {
                break;
            }
        }
        root
    }

    /// `avm1_root`, but disregards _lockroot
    #[no_dynamic]
    fn avm1_root_no_lock(self) -> DisplayObject<'gc> {
        let mut root = self;
        while let Some(parent) = root.avm1_parent() {
            if !parent.movie().is_action_script_3() {
                root = parent;
            } else {
                // We've traversed upwards into a loader AVM2 movie, so break.
                break;
            }
        }
        root
    }

    /// Obtain the top-most Stage or LoaderDisplay object of the display tree hierarchy, for use in mixed AVM.
    #[no_dynamic]
    fn avm1_stage(self) -> DisplayObject<'gc> {
        let mut root = self;
        loop {
            if let Some(parent) = root.parent() {
                if matches!(
                    parent,
                    DisplayObject::LoaderDisplay(_) | DisplayObject::Stage(_)
                ) {
                    return parent;
                }
                root = parent;
            } else {
                return root;
            }
        }
    }

    /// Obtain the top-most non-Stage parent of the display tree hierarchy, if
    /// a suitable object exists.
    ///
    /// This function implements the AVM2 concept of root clips. For the AVM1
    /// version, see `avm1_root`.
    #[no_dynamic]
    fn avm2_root(self) -> Option<DisplayObject<'gc>> {
        let mut parent = Some(self);
        while let Some(p) = parent {
            if p.is_root() {
                return parent;
            }
            if let Some(p_parent) = p.parent()
                && !p_parent.movie().is_action_script_3()
            {
                // We've traversed upwards into a loader AVM1 movie, so return the current parent.
                return parent;
            }
            parent = p.parent();
        }
        None
    }

    /// Obtain the root of the display tree hierarchy, if a suitable object
    /// exists.
    ///
    /// This implements the AVM2 concept of `stage`. Notably, it deliberately
    /// will fail to locate the current player's stage for objects that are not
    /// rooted to the DisplayObject hierarchy correctly. If you just want to
    /// access the current player's stage, grab it from the context.
    #[no_dynamic]
    fn avm2_stage(self, _context: &UpdateContext<'gc>) -> Option<DisplayObject<'gc>> {
        let mut parent = Some(self);
        while let Some(p) = parent {
            if p.as_stage().is_some() {
                return parent;
            }
            parent = p.parent();
        }
        None
    }

    /// Determine if this display object is currently on the stage.
    #[no_dynamic]
    fn is_on_stage(self, context: &UpdateContext<'gc>) -> bool {
        let mut ancestor = self.avm2_parent();
        while let Some(parent) = ancestor {
            if parent.avm2_parent().is_some() {
                ancestor = parent.avm2_parent();
            } else {
                break;
            }
        }

        let ancestor = ancestor.unwrap_or(self);
        DisplayObject::ptr_eq(ancestor, context.stage.into())
    }

    /// Assigns a default instance name `instanceN` to this object.
    #[no_dynamic]
    fn set_default_instance_name(self, context: &mut UpdateContext<'gc>) {
        if self.base().name().is_none() {
            let name = format!("instance{}", *context.instance_counter);
            self.set_name(context.gc(), AvmString::new_utf8(context.gc(), name));
            *context.instance_counter = context.instance_counter.wrapping_add(1);
        }
    }

    /// Assigns a default root name to this object.
    ///
    /// The default root names change based on the AVM configuration of the
    /// clip; AVM2 clips get `rootN` while AVM1 clips get blank strings.
    #[no_dynamic]
    fn set_default_root_name(self, context: &mut UpdateContext<'gc>) {
        if self.movie().is_action_script_3() {
            let name = AvmString::new_utf8(context.gc(), format!("root{}", self.depth() + 1));
            self.set_name(context.gc(), name);
        } else {
            self.set_name(context.gc(), istr!(context, ""));
        }
    }

    #[no_dynamic]
    fn clear_render_snapshots(self) {
        self.base().snapshots.clear();
        if let Some(container) = self.as_container() {
            for child in container.iter_render_list() {
                child.clear_render_snapshots();
            }
        }
    }

    /// Inform this object and its ancestors that it has visually changed and must be redrawn.
    /// If this object or any ancestor is marked as cacheAsBitmap, it will invalidate that cache.
    #[no_dynamic]
    fn invalidate_cached_bitmap(self) {
        invalidate_bitmap(self, snapshot::Change::VISUAL);
    }

    /// Retrieve a named property from the AVM1 object.
    ///
    /// This is required as some boolean properties in AVM1 can in fact hold any value.
    #[no_dynamic]
    fn get_avm1_boolean_property<F>(
        self,
        name: AvmString<'gc>,
        context: &mut UpdateContext<'gc>,
        default: F,
    ) -> bool
    where
        F: FnOnce(&mut UpdateContext<'gc>) -> bool,
    {
        if let Some(object) = self.object1() {
            let mut activation = Activation::from_nothing(
                context,
                Avm1ActivationIdentifier::root("[AVM1 Boolean Property]"),
                self.avm1_root(),
            );
            if let Ok(value) = object.get(name, &mut activation) {
                match value {
                    Avm1Value::Undefined => default(activation.context),
                    _ => value.as_bool(activation.swf_version()),
                }
            } else {
                default(activation.context)
            }
        } else {
            false
        }
    }

    #[no_dynamic]
    fn set_avm1_property(
        self,
        name: AvmString<'gc>,
        value: Avm1Value<'gc>,
        context: &mut UpdateContext<'gc>,
    ) {
        if let Some(object) = self.object1() {
            let mut activation = Activation::from_nothing(
                context,
                Avm1ActivationIdentifier::root("[AVM1 Property Set]"),
                self.avm1_root(),
            );
            let _ = object.set(name, value, &mut activation);
        }
    }

    fn as_drawing(&self) -> Option<RefMut<'_, Drawing>> {
        None
    }

    #[no_dynamic]
    fn as_container(self) -> Option<DisplayObjectContainer<'gc>> {
        match self {
            Self::Avm1Button(dobj) => Some(DisplayObjectContainer::Avm1Button(dobj)),
            Self::LoaderDisplay(dobj) => Some(DisplayObjectContainer::LoaderDisplay(dobj)),
            Self::MovieClip(dobj) => Some(DisplayObjectContainer::MovieClip(dobj)),
            Self::Stage(dobj) => Some(DisplayObjectContainer::Stage(dobj)),
            _ => None,
        }
    }
}

pub enum DisplayObjectPtr {}

macro_rules! impl_downcast_methods {
    ($(
        $vis:vis fn $fn_name:ident for $variant:ident;
    )*) => { $(
        #[doc = concat!("Downcast this display object as a `", stringify!($variant), "`.")]
        #[inline(always)]
        $vis fn $fn_name(self) -> Option<$variant<'gc>> {
            if let Self::$variant(obj) = self {
                Some(obj)
            } else {
                None
            }
        }
    )* }
}

impl<'gc> DisplayObject<'gc> {
    pub fn ptr_eq<T: TDisplayObject<'gc>>(a: T, b: T) -> bool {
        std::ptr::eq(a.as_ptr(), b.as_ptr())
    }

    pub fn option_ptr_eq(a: Option<DisplayObject<'gc>>, b: Option<DisplayObject<'gc>>) -> bool {
        a.map(|o| o.as_ptr()) == b.map(|o| o.as_ptr())
    }

    impl_downcast_methods! {
        pub fn as_stage for Stage;
        pub fn as_avm1_button for Avm1Button;
        pub fn as_avm2_button for Avm2Button;
        pub fn as_movie_clip for MovieClip;
        pub fn as_edit_text for EditText;
        pub fn as_text_line for TextLine;
        pub fn as_text for Text;
        pub fn as_morph_shape for MorphShape;
        pub fn as_video for Video;
        pub fn as_bitmap for Bitmap;
    }

    pub fn as_interactive(self) -> Option<InteractiveObject<'gc>> {
        match self {
            Self::Avm1Button(dobj) => Some(InteractiveObject::Avm1Button(dobj)),
            Self::Avm2Button(dobj) => Some(InteractiveObject::Avm2Button(dobj)),
            Self::EditText(dobj) => Some(InteractiveObject::EditText(dobj)),
            Self::TextLine(dobj) => Some(InteractiveObject::TextLine(dobj)),
            Self::LoaderDisplay(dobj) => Some(InteractiveObject::LoaderDisplay(dobj)),
            Self::MovieClip(dobj) => Some(InteractiveObject::MovieClip(dobj)),
            Self::Stage(dobj) => Some(InteractiveObject::Stage(dobj)),
            _ => None,
        }
    }

    pub fn downgrade(self) -> DisplayObjectWeak<'gc> {
        match self {
            DisplayObject::MovieClip(mc) => DisplayObjectWeak::MovieClip(mc.downgrade()),
            DisplayObject::LoaderDisplay(l) => DisplayObjectWeak::LoaderDisplay(l.downgrade()),
            DisplayObject::Bitmap(b) => DisplayObjectWeak::Bitmap(b.downgrade()),
            _ => panic!("Downgrade not yet implemented for {self:?}"),
        }
    }
}

bitflags! {
    /// Bit flags used by `DisplayObject`.
    #[derive(Clone, Copy)]
    struct DisplayObjectFlags: u32 {
        /// Whether this object has been removed from the display list.
        /// Necessary in AVM1 to throw away queued actions from removed movie clips.
        const AVM1_REMOVED             = 1 << 0;

        /// If this object is visible (`_visible` property).
        const VISIBLE                  = 1 << 1;

        /// Whether the `_xscale`, `_yscale` and `_rotation` of the object have been calculated and cached.
        const SCALE_ROTATION_CACHED    = 1 << 2;

        /// Whether this object has been transformed by ActionScript.
        /// When this flag is set, changes from SWF `PlaceObject` tags are ignored.
        const TRANSFORMED_BY_SCRIPT    = 1 << 3;

        /// Whether this object has been placed in a container by ActionScript 3.
        /// When this flag is set, changes from SWF `RemoveObject` tags are ignored.
        // TODO [KJ] Can we repurpose it to cover PLACED_BY_AVM1_SCRIPT too?
        const PLACED_BY_AVM2_SCRIPT    = 1 << 4;

        /// Whether this object has been instantiated by a SWF tag.
        /// When this flag is set, attempts to change the object's name from AVM2 throw an exception.
        const INSTANTIATED_BY_TIMELINE = 1 << 5;

        /// Whether this object is a "root", the top-most display object of a loaded SWF or Bitmap.
        /// Used by `MovieClip.getBytesLoaded` in AVM1 and `DisplayObject.root` in AVM2.
        const IS_ROOT                  = 1 << 6;

        /// Whether this object has `_lockroot` set to true, in which case
        /// it becomes the _root of itself and of any children
        const LOCK_ROOT                = 1 << 7;

        /// Whether this object will be cached to bitmap.
        const CACHE_AS_BITMAP          = 1 << 8;

        /// Whether this object has a scroll rectangle applied.
        const HAS_SCROLL_RECT          = 1 << 9;

        /// Whether this object has an explicit name.
        const HAS_EXPLICIT_NAME        = 1 << 10;

        /// Flag set when we should skip running our next 'enterFrame'
        /// for ourself and our children.
        /// This is set for objects constructed from ActionScript,
        /// which are observed to lag behind objects placed by the timeline
        /// (even if they are both placed in the same frame)
        const SKIP_NEXT_ENTER_FRAME    = 1 << 11;

        /// If this object has already had `invalidate_cached_bitmap` called this frame
        const CACHE_INVALIDATED        = 1 << 12;

        /// If this AVM1 object is pending removal (will be removed on the next frame).
        const AVM1_PENDING_REMOVAL     = 1 << 13;

        /// Whether this object has matrix3D (used for stubbing).
        const HAS_MATRIX3D_STUB        = 1 << 14;

        /// Whether this object has been placed by an AVM1 method,
        /// i.e. attachMovie, createEmptyMovieClip, duplicateMovieClip.
        // TODO [KJ] Can this be merged with PLACED_BY_AVM2_SCRIPT?
        const PLACED_BY_AVM1_SCRIPT    = 1 << 15;

        /// Whether this object was placed by the timeline on a `MovieClip`
        /// before the `MovieClip` had its AVM2 object constructed. Such objects
        /// are only instantiated by `Sprite.constructChildren`, which is
        /// usually called when `super()` is called in a `Sprite` subclass.
        /// However, if `super()` (and therefore `Sprite.constructChildren()`)
        /// is never called, the object will never be instantiated. We mark all
        /// objects placed by the timeline on a load frame with this flag to
        /// ensure that `MovieClip::construct_frame` does not instantiate them
        /// (they need to be instantiated "manually" by
        /// `Sprite.constructChildren`).
        const MANUAL_FRAME_CONSTRUCT  = 1 << 16;

        /// Whether this object is being removed by `removeChild`,
        /// `removeChildAt` or `removeChildren`, which dispatch its removal
        /// events before removing it. Removing it again with these methods in
        /// the meantime throws an error.
        const BEING_REMOVED_BY_AVM2   = 1 << 17;

        /// A MovieClip subtree with no pending construction work.
        const CONSTRUCTION_CLEAN = 1 << 18;

        /// An initialized AVM2 subtree with no playing clips or queued tags.
        const ENTER_FRAME_IDLE = 1 << 19;

        /// A constructed subtree with no fresh frame scripts or queued gotos.
        const FRAME_SCRIPTS_IDLE = 1 << 20;

        /// Sticky markers used only by the button lifecycle candidate.
        const SUBTREE_HAS_BUTTON = 1 << 21;
        const ORPHAN_WORKLIST_OBSERVED = 1 << 23;
        const BUTTON_STATE_ROOT = 1 << 22;
        /// Effective cacheAsBitmap, including filters, before the first cached draw.
        const BITMAP_CACHE_ENABLED = 1 << 24;
        /// A projection was explicitly installed, including the default projection.
        const HAS_PERSPECTIVE_PROJECTION = 1 << 25;
        /// The last render committed a scroll rectangle, including an empty one.
        const RENDERED_SCROLL_RECT = 1 << 26;
    }
}

bitflags! {
    /// Defines how hit testing should be performed.
    /// Used for mouse picking and ActionScript's hitTestClip functions.
    #[derive(Clone, Copy)]
    pub struct HitTestOptions: u8 {
        /// Ignore objects used as masks (setMask / clipDepth).
        const SKIP_MASK = 1 << 0;

        /// Ignore objects with the ActionScript's visibility flag turned off.
        const SKIP_INVISIBLE = 1 << 1;

        /// Check only the specified object. Ignore any children of that object.
        const SKIP_CHILDREN = 1 << 2;

        /// The options used for `hitTest` calls in ActionScript.
        const AVM_HIT_TEST = Self::SKIP_MASK.bits();

        /// The options used for mouse picking, such as clicking on buttons.
        const MOUSE_PICK = Self::SKIP_MASK.bits() | Self::SKIP_INVISIBLE.bits();
    }
}

/// A binding from a property of an AVM1 StageObject to an EditText text field.
#[derive(Copy, Clone, Collect)]
#[collect(no_drop)]
pub struct Avm1TextFieldBinding<'gc> {
    pub text_field: EditText<'gc>,
    pub variable_name: AvmString<'gc>,
}

impl<'gc> Avm1TextFieldBinding<'gc> {
    pub fn bind_variables(activation: &mut Activation<'_, 'gc>) {
        // Check all unbound text fields to see if they apply to this object.
        // TODO: Replace with `Vec::drain_filter` when stable.
        let mut i = 0;
        let mut len = activation.context.unbound_text_fields.len();
        while i < len {
            if activation.context.unbound_text_fields[i]
                .try_bind_text_field_variable(activation, false)
            {
                activation.context.unbound_text_fields.swap_remove(i);
                len -= 1;
            } else {
                i += 1;
            }
        }
    }

    /// Registers a text field variable binding for this stage object.
    /// Whenever a property with the given name is changed, we should change the text in the text field.
    pub fn register_binding(self, dobj: DisplayObject<'gc>, mc: &Mutation<'gc>) {
        if let Some(mut bindings) = dobj.avm1_text_field_bindings_mut(mc) {
            bindings.push(self);
        }
    }

    /// Removes a text field binding for the given text field.
    /// Does not place the text field on the unbound list.
    /// Caller is responsible for placing the text field on the unbound list, if necessary.
    pub fn clear_binding(dobj: DisplayObject<'gc>, text_field: EditText<'gc>, mc: &Mutation<'gc>) {
        if let Some(mut bindings) = dobj.avm1_text_field_bindings_mut(mc) {
            bindings.retain(|b| !DisplayObject::ptr_eq(text_field, b.text_field));
        }
    }

    /// Clears all text field bindings from this stage object, and places the textfields on the unbound list.
    /// This is called when the object is removed from the stage.
    pub fn unregister_bindings(dobj: DisplayObject<'gc>, context: &mut UpdateContext<'gc>) {
        let mc = context.gc();
        if let Some(mut bindings) = dobj.avm1_text_field_bindings_mut(mc) {
            for binding in bindings.drain(..) {
                binding.text_field.clear_bound_display_object(context);
                context.unbound_text_fields.push(binding.text_field);
            }
        }
    }
}

/// Represents the sound transform of sounds played inside a Flash MovieClip.
/// Every value is a percentage (0-100), but out of range values are allowed.
/// In AVM1, this is returned by `Sound.getTransform`.
/// In AVM2, this is returned by `Sprite.soundTransform`.
#[derive(Debug, PartialEq, Eq, Copy, Clone)]
pub struct SoundTransform {
    pub volume: i32,
    pub left_to_left: i32,
    pub left_to_right: i32,
    pub right_to_left: i32,
    pub right_to_right: i32,
}

impl SoundTransform {
    pub const MAX_VOLUME: i32 = 100;

    /// Applies another SoundTransform on top of this SoundTransform.
    #[must_use]
    pub fn concat(mut self, other: SoundTransform) -> SoundTransform {
        const MAX_VOLUME: i64 = SoundTransform::MAX_VOLUME as i64;

        // It seems like Flash masks the results below to 30-bit integers:
        // * Specifically, 0x40000000, -0x40000000 and -0x80000000 are equivalent to zero.
        // Negative values are equivalent to their absolute value.
        const MASK: i32 = (1 << 30) - 1;

        self.volume =
            (i64::from(self.volume) * i64::from(other.volume) / MAX_VOLUME).abs() as i32 & MASK;

        // This is a 2x2 matrix multiply between the transforms.
        // Done with integer math to match Flash behavior.
        let ll0: i64 = self.left_to_left.into();
        let lr0: i64 = self.left_to_right.into();
        let rl0: i64 = self.right_to_left.into();
        let rr0: i64 = self.right_to_right.into();
        let ll1: i64 = other.left_to_left.into();
        let lr1: i64 = other.left_to_right.into();
        let rl1: i64 = other.right_to_left.into();
        let rr1: i64 = other.right_to_right.into();
        self.left_to_left = ((ll0 * ll1 + rl0 * lr1) / MAX_VOLUME) as i32 & MASK;
        self.left_to_right = ((lr0 * ll1 + rr0 * lr1) / MAX_VOLUME) as i32 & MASK;
        self.right_to_left = ((ll0 * rl1 + rl0 * rr1) / MAX_VOLUME) as i32 & MASK;
        self.right_to_right = ((lr0 * rl1 + rr0 * rr1) / MAX_VOLUME) as i32 & MASK;

        self
    }

    /// Returns the pan of this transform.
    /// -100 is full left and 100 is full right.
    /// This matches the behavior of AVM1 `Sound.getPan()`
    pub fn pan(&self) -> i32 {
        // It's not clear why Flash has the weird `abs` behavior, but this
        // matches the values that Flash returns (see `sound` regression test).
        if self.left_to_left != Self::MAX_VOLUME {
            Self::MAX_VOLUME - self.left_to_left.abs()
        } else {
            self.right_to_right.abs() - Self::MAX_VOLUME
        }
    }

    /// Modifies the pan of this transform.
    /// -100 is full left and 100 is full right.
    /// This matches the behavior of AVM1 `Sound.setPan()`.
    #[must_use]
    pub fn with_pan(mut self, pan: i32) -> SoundTransform {
        if pan >= 0 {
            self.left_to_left = Self::MAX_VOLUME - pan;
            self.right_to_right = Self::MAX_VOLUME;
        } else {
            self.left_to_left = Self::MAX_VOLUME;
            self.right_to_right = Self::MAX_VOLUME + pan;
        }
        self.left_to_right = 0;
        self.right_to_left = 0;
        self
    }

    pub fn from_avm2_object(as3_st: Avm2Object<'_>) -> Self {
        let sound_transform = as3_st
            .as_sound_transform()
            .expect("Should pass SoundTransform");

        SoundTransform {
            left_to_left: (sound_transform.left_to_left() * 100.0) as i32,
            left_to_right: (sound_transform.left_to_right() * 100.0) as i32,
            right_to_left: (sound_transform.right_to_left() * 100.0) as i32,
            right_to_right: (sound_transform.right_to_right() * 100.0) as i32,
            volume: (sound_transform.volume() * 100.0) as i32,
        }
    }

    pub fn into_avm2_object<'gc>(
        self,
        activation: &mut Avm2Activation<'_, 'gc>,
    ) -> Result<Avm2Object<'gc>, Avm2Error<'gc>> {
        let as3_st = activation
            .avm2()
            .classes()
            .soundtransform
            .construct(activation, &[])?
            .as_object()
            .unwrap()
            .as_sound_transform()
            .unwrap();

        as3_st.set_left_to_left(self.left_to_left as f64 / 100.0);
        as3_st.set_left_to_right(self.left_to_right as f64 / 100.0);
        as3_st.set_right_to_left(self.right_to_left as f64 / 100.0);
        as3_st.set_right_to_right(self.right_to_right as f64 / 100.0);
        as3_st.set_volume(self.volume as f64 / 100.0);

        Ok(as3_st.into())
    }
}

impl Default for SoundTransform {
    fn default() -> Self {
        Self {
            volume: 100,
            left_to_left: 100,
            left_to_right: 0,
            right_to_left: 0,
            right_to_right: 100,
        }
    }
}

/// A version of `DisplayObject` that holds weak pointers.
/// Currently, this is only used by orphan handling, so we only
/// need two variants. If other use cases arise, feel free
/// to add more variants.
#[derive(Copy, Clone, Collect)]
#[collect(no_drop)]
pub enum DisplayObjectWeak<'gc> {
    MovieClip(MovieClipWeak<'gc>),
    LoaderDisplay(LoaderDisplayWeak<'gc>),
    Bitmap(BitmapWeak<'gc>),
}

impl<'gc> DisplayObjectWeak<'gc> {
    pub(crate) fn is_dropped(self) -> bool {
        match self {
            Self::MovieClip(clip) => clip.is_dropped(),
            Self::LoaderDisplay(loader) => loader.is_dropped(),
            Self::Bitmap(bitmap) => bitmap.is_dropped(),
        }
    }

    pub fn as_ptr(&self) -> *const DisplayObjectPtr {
        match self {
            DisplayObjectWeak::MovieClip(mc) => mc.as_ptr(),
            DisplayObjectWeak::LoaderDisplay(ld) => ld.as_ptr(),
            DisplayObjectWeak::Bitmap(b) => b.as_ptr(),
        }
    }

    pub fn upgrade(&self, mc: &Mutation<'gc>) -> Option<DisplayObject<'gc>> {
        match self {
            DisplayObjectWeak::MovieClip(movie) => movie.upgrade(mc).map(|m| m.into()),
            DisplayObjectWeak::LoaderDisplay(ld) => ld.upgrade(mc).map(|ld| ld.into()),
            DisplayObjectWeak::Bitmap(b) => b.upgrade(mc).map(|ld| ld.into()),
        }
    }
}

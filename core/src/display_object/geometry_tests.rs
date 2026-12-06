use super::*;

#[test]
#[cfg(target_pointer_width = "64")]
fn ordinary_shape_and_clip_instances_have_compact_gc_blocks() {
    let player = crate::player::PlayerBuilder::new().build();
    player.lock().unwrap().mutate_with_update_context(|context| {
        let shape = Graphic::empty(context);
        let mc = context.gc();
        let clip = MovieClip::new(context.stage.movie(), mc);
        let start = mc.metrics().total_gc_bytes();
        std::hint::black_box(shape.instantiate(mc));
        let after_shape = mc.metrics().total_gc_bytes();
        std::hint::black_box(clip.instantiate(mc));
        let shape_bytes = after_shape - start;
        let clip_bytes = mc.metrics().total_gc_bytes() - after_shape;
        assert!(
            shape_bytes <= 384 && clip_bytes <= 768,
            "ordinary 2D instances including GC headers: Shape {shape_bytes}, MovieClip {clip_bytes} bytes"
        );
        let geometry_bytes = std::mem::size_of::<DisplayObjectGeometry>();
        // A 64-bit Shape and MovieClip used 440 and 816 bytes with inline geometry.
        assert!(shape_bytes + geometry_bytes <= 440 && clip_bytes + geometry_bytes <= 816);
    });
}

#[test]
fn movie_load_preserves_projection_and_the_previous_rendered_scroll_until_render() {
    let owner = crate::PlayerBuilder::new().build();
    let mut player = owner.lock().unwrap();
    player.mutate_with_update_context(|context| {
        let clip = MovieClip::new(context.stage.movie(), context.gc());
        clip.set_has_scroll_rect(true);
        let mut projection = PerspectiveProjection {
            center: (0.0, 15.0),
            ..Default::default()
        };
        assert!(clip.base().set_perspective_projection(Some(projection)));
        projection.center.0 = -0.0;
        assert!(!clip.base().set_perspective_projection(Some(projection)));
        context.stage.replace_at_depth(context, clip.into(), 10);
    });
    player.render().unwrap();
    player.mutate_with_update_context(|context| {
        let clip = context.stage.child_by_depth(10).unwrap();
        assert_eq!(clip.scroll_rect(), Some(Rectangle::default()));
        clip.base().reset_for_movie_load();
        assert!(!clip.has_scroll_rect());
        assert_eq!(clip.scroll_rect(), Some(Rectangle::default()));
        let projection = clip.base().perspective_projection().unwrap();
        assert!(projection.center.0.is_sign_negative());
    });
    player.render().unwrap();
    player.mutate_with_update_context(|context| {
        let clip = context.stage.child_by_depth(10).unwrap();
        assert_eq!(clip.scroll_rect(), None);
        assert!(clip.base().perspective_projection().is_some());
    });
}

#[test]
fn default_geometry_stays_unallocated_after_clears_and_render() {
    let owner = crate::player::PlayerBuilder::new().build();
    let mut player = owner.lock().unwrap();
    player.mutate_with_update_context(|context| {
        let shape = Graphic::empty(context);
        shape.set_has_scroll_rect(false);
        shape.set_next_scroll_rect(Rectangle::default());
        shape.set_scaling_grid(Rectangle::default());
        shape.set_perspective_projection(None);
        context.stage.replace_at_depth(context, shape.into(), 10);
    });
    player.render().unwrap();
    player.mutate_with_update_context(|context| {
        let shape = context.stage.child_by_depth(10).unwrap();
        assert!(shape.base().geometry.get().is_none());
        assert_eq!(shape.scroll_rect(), None);
        assert_eq!(shape.scaling_grid(), Rectangle::default());
    });
}

#[test]
fn cloned_shapes_commit_scroll_rects_independently_of_grid_and_projection() {
    let owner = crate::player::PlayerBuilder::new().build();
    let mut player = owner.lock().unwrap();
    let scroll = Rectangle::ZERO
        .with_width(Twips::new(320))
        .with_height(Twips::new(280));
    let grid = Rectangle::ZERO
        .with_width(Twips::new(160))
        .with_height(Twips::new(100));
    let projection = PerspectiveProjection {
        field_of_view: 40.0,
        center: (12.0, 8.0),
    };
    player.mutate_with_update_context(|context| {
        let shape = Graphic::empty(context);
        shape.set_has_scroll_rect(true);
        shape.set_next_scroll_rect(scroll);
        shape.set_scaling_grid(grid);
        shape.set_perspective_projection(Some(projection));
        let twin = shape.instantiate(context.gc());
        context.stage.replace_at_depth(context, shape.into(), 10);
        context.stage.replace_at_depth(context, twin.into(), 11);
        assert_eq!(twin.scroll_rect(), None);
        assert_eq!(twin.next_scroll_rect(), scroll);
    });
    player.render().unwrap();
    player.mutate_with_update_context(|context| {
        let first = context.stage.child_by_depth(10).unwrap();
        let twin = context.stage.child_by_depth(11).unwrap();
        assert_eq!(first.scroll_rect(), Some(scroll));
        assert_eq!(twin.scroll_rect(), Some(scroll));
        assert_eq!(twin.scaling_grid(), grid);
        assert_eq!(twin.base().perspective_projection(), Some(projection));
        twin.set_has_scroll_rect(false);
        twin.set_next_scroll_rect(grid);
        twin.set_scaling_grid(Rectangle::default());
        twin.set_perspective_projection(None);
        assert_eq!(first.next_scroll_rect(), scroll);
        assert_eq!(first.scaling_grid(), grid);
        assert_eq!(first.base().perspective_projection(), Some(projection));
        assert_eq!(twin.scroll_rect(), Some(scroll));
    });
    player.render().unwrap();
    player.mutate_with_update_context(|context| {
        let first = context.stage.child_by_depth(10).unwrap();
        let twin = context.stage.child_by_depth(11).unwrap();
        assert_eq!(first.scroll_rect(), Some(scroll));
        assert_eq!(twin.scroll_rect(), None);
        assert_eq!(twin.next_scroll_rect(), grid);
    });
}

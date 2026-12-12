use crate::matrix::Matrix;
use crate::perspective_projection::PerspectiveProjection;
use swf::ColorTransform;

/// A host may opt a particular display-list draw into derived sampling.
/// The marker is local to this draw. It must never descend into a UI child.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DisplayTarget {
    pub group: u64,
    /// The player fills these after classification. Different players of
    /// the same symbols have independent timeline boundaries.
    pub instance: u64,
    pub raster_hash: u64,
    pub frame: u32,
    /// Zero means that the length of a split movie is not known yet.
    pub count: u32,
    pub public: bool,
    pub rasterized: bool,
}

/// Test class names (namespace, local name) and instance names (empty
/// namespace, name) from the nearest parent out. Stop at the first rejection.
/// A classifier that consults ancestors stays live even on a negative match.
pub type DisplayParents<'a> = dyn Fn(&mut dyn FnMut(&str, &str) -> bool) -> bool + 'a;

pub struct DisplayObjectInfo<'a> {
    pub package: &'a str,
    pub class: &'a str,
    pub movie_url: &'a str,
    pub movie_data: &'a [u8],
    pub movie_id: u64,
    pub is_bitmap: bool,
    pub current: u16,
    pub total: u16,
    pub all_parent_names: &'a DisplayParents<'a>,
}
pub type DisplayClassifier = fn(&DisplayObjectInfo<'_>) -> Option<DisplayTarget>;

/// Represents the transform for a DisplayObject.
/// This includes both the transformation matrix and the color transform.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Transform {
    pub matrix: Matrix,
    pub display_target: Option<std::sync::Arc<DisplayTarget>>,
    pub tz: f64,
    pub color_transform: ColorTransform,
    pub perspective_projection: Option<PerspectiveProjection>,
}

impl Transform {
    /// The stage stack and retained instance updates must perform the same
    /// sequence of Twips and fixed-point color multiplications.
    pub fn concat(&self, local: &Self) -> Self {
        Self {
            matrix: self.matrix * local.matrix,
            display_target: local.display_target.clone(),
            color_transform: self.color_transform * local.color_transform,
            tz: self.tz + local.tz,
            perspective_projection: Default::default(),
        }
    }
}

pub struct TransformStack(Vec<Transform>);

impl TransformStack {
    pub fn new() -> Self {
        Self(vec![Transform::default()])
    }

    pub fn push(&mut self, transform: &Transform) {
        self.0.push(self.0.last().unwrap().concat(transform));
    }

    pub fn pop(&mut self) {
        assert!(self.0.len() > 1, "Transform stack underflow");
        self.0.pop();
    }

    pub fn transform(&self) -> Transform {
        self.0[self.0.len() - 1].clone()
    }
}

impl Default for TransformStack {
    fn default() -> Self {
        TransformStack::new()
    }
}

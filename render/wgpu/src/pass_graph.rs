//! Stable native pass dependencies. Versions describe logical content; physical
//! temporary lifetimes span every version and are never shortened by a write.

use crate::filters::graph::{FilterGraph, FilterStep};
use crate::gpu_runtime::{RenderFailure, RenderFailureKind};
use crate::render_snapshot::{
    MaskCommand, RenderSnapshot, ResourceKey, ResourceRecipe, ResourceVersion, SnapshotBlend,
    SnapshotCommand, SnapshotNode,
};
use fnv::FnvHashMap as HashMap;
use ruffle_render::region::RenderRect;
use swf::{BlendMode, Color};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GraphResource {
    Output,
    External(ResourceKey),
    Temporary(u32),
    Stencil(u32),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Version {
    pub resource: GraphResource,
    pub version: u64,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Load {
    Clear(Color),
    Load,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureKey {
    pub width: u32,
    pub height: u32,
    pub samples: u32,
    pub format: wgpu::TextureFormat,
    pub usage: wgpu::TextureUsages,
}
impl TextureKey {
    fn bytes(self) -> Result<u64, RenderFailure> {
        let bytes = u64::from(self.width)
            .checked_mul(u64::from(self.height))
            .and_then(|v| v.checked_mul(u64::from(self.format.block_copy_size(None).unwrap_or(4))))
            .and_then(|v| v.checked_mul(u64::from(self.samples) + u64::from(self.samples > 1)))
            .ok_or_else(|| invalid("graph texture size overflow"))?;
        Ok(bytes)
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct Attachment {
    pub resource: GraphResource,
    pub bounds: RenderRect,
    pub load: Load,
    pub store: bool,
    pub samples: u32,
    pub resolve: bool,
    pub stencil: Option<GraphResource>,
    pub stencil_depth: u32,
}
#[derive(Clone, Debug)]
pub enum PassKind {
    Upload(ResourceRecipe),
    Prepare(ResourceRecipe),
    Clear,
    Draw(smallvec::SmallVec<[SnapshotNode; 1]>),
    Mask(MaskCommand),
    Blend(SnapshotBlend),
    AlphaMask,
    Copy { source_bounds: RenderRect },
    Readback,
    Filter { step: FilterStep, compute: bool },
    Opaque(SnapshotNode),
}
#[derive(Clone, Debug)]
pub struct Pass {
    pub kind: PassKind,
    // Writes precede reads so an adjacent draw can append another input at
    // the end of the graph without moving any earlier pass's versions.
    write_start: usize,
    read_start: usize,
    end: usize,
    pub dependencies: smallvec::SmallVec<[usize; 4]>,
    pub attachment: Option<Attachment>,
    pub bounds: RenderRect,
    pub submit_after: bool,
}

impl Pass {
    pub fn reads<'a>(&self, versions: &'a [Version]) -> &'a [Version] {
        &versions[self.read_start..self.end]
    }

    pub fn writes<'a>(&self, versions: &'a [Version]) -> &'a [Version] {
        &versions[self.write_start..self.read_start]
    }
}

/// Linear filter consumers of a rendered cache attachment. Dependency indices
/// retain their positions in the graph that produced the source pixels.
pub struct FilterPasses {
    pub source: Version,
    pub first: usize,
    pub passes: Vec<Pass>,
    pub versions: Vec<Version>,
}
#[derive(Clone, Debug)]
pub struct Lifetime {
    pub resource: GraphResource,
    pub first: usize,
    pub last: usize,
    pub key: Option<TextureKey>,
    pub bytes: u64,
}
impl Lifetime {
    pub fn can_alias(&self, other: &Self) -> bool {
        matches!(
            (self.resource, other.resource),
            (GraphResource::Temporary(_), GraphResource::Temporary(_))
        ) && self.key.is_some()
            && self.key == other.key
            && (self.last < other.first || other.last < self.first)
    }
}
#[derive(Clone, Debug, Default)]
struct AccessState {
    version: u64,
    writer: Option<usize>,
    readers: smallvec::SmallVec<[usize; 1]>,
}
#[derive(Clone, Debug, Default)]
pub struct PassGraph {
    pub passes: Vec<Pass>,
    pub versions: Vec<Version>,
    states: HashMap<GraphResource, AccessState>,
    textures: HashMap<GraphResource, TextureKey>,
    shape_inputs: HashMap<ResourceKey, Vec<ResourceVersion>>,
    next_temporary: u32,
    next_stencil: u32,
    direct: bool,
}
fn invalid(message: &str) -> RenderFailure {
    RenderFailure::new(RenderFailureKind::Validation, message)
}
impl PassGraph {
    pub fn import(&mut self, resource: ResourceVersion) -> GraphResource {
        let key = GraphResource::External(resource.key);
        self.states.entry(key).or_insert_with(|| AccessState {
            version: resource.version,
            ..Default::default()
        });
        key
    }
    pub fn compile(
        snapshot: &RenderSnapshot,
        bounds: RenderRect,
        samples: u32,
        load: Load,
    ) -> Result<Self, RenderFailure> {
        if bounds.width == 0 || bounds.height == 0 || samples == 0 {
            return Err(invalid("empty graph attachment"));
        }
        let mut graph = Self {
            passes: Vec::new(),
            versions: Vec::new(),
            states: HashMap::with_capacity_and_hasher(
                snapshot.recipes.len().saturating_add(2),
                Default::default(),
            ),
            textures: HashMap::default(),
            shape_inputs: HashMap::default(),
            next_temporary: 0,
            next_stencil: 0,
            direct: true,
        };
        for recipe in &snapshot.recipes {
            let resource = match recipe {
                ResourceRecipe::Bitmap { resource, .. }
                | ResourceRecipe::Shape { resource, .. }
                | ResourceRecipe::Resident(resource) => *resource,
            };
            graph
                .states
                .entry(GraphResource::External(resource.key))
                .or_default()
                .version = resource.version;
            if let ResourceRecipe::Shape {
                resource, bitmaps, ..
            } = recipe
            {
                graph
                    .shape_inputs
                    .insert(resource.key, bitmaps.iter().map(|(_, r)| *r).collect());
            }
        }
        // CPU recipes are an explicit preparation prefix, before any attachment writes.
        for recipe in &snapshot.recipes {
            match recipe {
                ResourceRecipe::Bitmap {
                    resource,
                    pixels,
                    coverage,
                } => {
                    let _ = pixels.data();
                    let _ = coverage;
                    graph
                        .states
                        .entry(GraphResource::External(resource.key))
                        .or_default()
                        .version = resource
                        .version
                        .checked_sub(1)
                        .ok_or_else(|| invalid("zero upload version"))?;
                    graph.add(
                        PassKind::Upload(recipe.clone()),
                        &[],
                        &[GraphResource::External(resource.key)],
                        None,
                        bounds,
                        true,
                    )?;
                }
                ResourceRecipe::Shape {
                    resource,
                    geometry: Some(_),
                    bitmaps,
                    ..
                } => {
                    graph
                        .states
                        .entry(GraphResource::External(resource.key))
                        .or_default()
                        .version = resource
                        .version
                        .checked_sub(1)
                        .ok_or_else(|| invalid("zero shape version"))?;
                    graph.add(
                        PassKind::Prepare(recipe.clone()),
                        &bitmaps
                            .iter()
                            .map(|(_, r)| GraphResource::External(r.key))
                            .collect::<Vec<_>>(),
                        &[GraphResource::External(resource.key)],
                        None,
                        bounds,
                        true,
                    )?;
                }
                _ => {}
            }
        }
        graph.list(
            &snapshot.commands,
            GraphResource::Output,
            bounds,
            samples,
            load,
            None,
        )?;
        Ok(graph)
    }
    pub fn direct_attachment(&self) -> bool {
        self.direct
    }
    pub fn texture_bytes(&self, resource: GraphResource) -> Result<u64, RenderFailure> {
        self.textures
            .get(&resource)
            .map_or(Ok(0), |key| key.bytes())
    }
    pub fn temporary(
        &mut self,
        bounds: RenderRect,
        samples: u32,
    ) -> Result<GraphResource, RenderFailure> {
        self.temporary_with_format(
            bounds,
            samples,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureUsages::empty(),
        )
    }
    fn temporary_with_format(
        &mut self,
        bounds: RenderRect,
        samples: u32,
        format: wgpu::TextureFormat,
        extra_usage: wgpu::TextureUsages,
    ) -> Result<GraphResource, RenderFailure> {
        let resource = GraphResource::Temporary(self.next_temporary);
        self.next_temporary = self
            .next_temporary
            .checked_add(1)
            .ok_or_else(|| invalid("too many graph temporaries"))?;
        let key = TextureKey {
            width: bounds.width,
            height: bounds.height,
            samples,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST
                | extra_usage,
        };
        key.bytes()?;
        self.textures.insert(resource, key);
        Ok(resource)
    }
    /// Append filters to the completed draw plan, then transfer only that
    /// suffix to the filter encoder. The draw encoder consumes the prefix.
    pub fn take_filter_chain(
        &mut self,
        filters: &[ruffle_render::filters::Filter],
        bounds: RenderRect,
        format: wgpu::TextureFormat,
        compute_groups_limit: u32,
    ) -> Result<FilterPasses, RenderFailure> {
        use ruffle_render::filters::Filter;
        use ruffle_render::pixel_bender_support::{ImageInputTexture, PixelBenderShaderArgument};

        let first = self.passes.len();
        let first_version = self.versions.len();
        let source = Version {
            resource: GraphResource::Output,
            version: self
                .states
                .get(&GraphResource::Output)
                .ok_or_else(|| invalid("filter chain has no rendered source"))?
                .version,
        };
        let mut previous = source.resource;
        // CommandTarget::color_texture supplies the single-sampled resolve image.
        for step in FilterGraph::new(filters, format == wgpu::TextureFormat::Rgba8Unorm).steps {
            let mut reads: smallvec::SmallVec<[GraphResource; 2]> = smallvec::smallvec![previous];
            let mut read_bitmap = |bitmap| -> Result<(), RenderFailure> {
                reads.push(self.import(crate::render_snapshot::bitmap_version(bitmap)?));
                Ok(())
            };
            if let FilterStep::Single(index) = &step {
                match &filters[*index] {
                    Filter::DisplacementMapFilter(filter) => {
                        if let Some(bitmap) = &filter.map_bitmap {
                            read_bitmap(bitmap)?;
                        }
                    }
                    Filter::ShaderFilter(filter) => {
                        // ShaderFilter binds the chain source to the first image argument.
                        for texture in filter
                            .shader_args
                            .iter()
                            .filter_map(|arg| match arg {
                                PixelBenderShaderArgument::ImageInput { texture, .. } => {
                                    Some(texture)
                                }
                                _ => None,
                            })
                            .skip(1)
                        {
                            if let Some(ImageInputTexture::Bitmap(bitmap)) = texture {
                                read_bitmap(bitmap)?;
                            }
                        }
                    }
                    _ => {}
                }
            }
            let compute = matches!(&step, FilterStep::Pointwise(range)
                if bounds.width.div_ceil(8).max(bounds.height.div_ceil(8)) <= compute_groups_limit
                && matches!(&filters[range.end - 1], Filter::ColorMatrixFilter(matrix)
                    if crate::filters::graph::channel_permutation(matrix).is_some()));
            let usage = if compute {
                wgpu::TextureUsages::STORAGE_BINDING
            } else {
                wgpu::TextureUsages::empty()
            };
            let next = self.temporary_with_format(bounds, 1, format, usage)?;
            self.add(
                PassKind::Filter { step, compute },
                &reads,
                &[next],
                None,
                bounds,
                false,
            )?;
            previous = next;
        }
        let mut passes = self.passes.split_off(first);
        for pass in &mut passes {
            pass.write_start -= first_version;
            pass.read_start -= first_version;
            pass.end -= first_version;
        }
        Ok(FilterPasses {
            source,
            first,
            passes,
            versions: self.versions.split_off(first_version),
        })
    }
    fn append_draw(
        &mut self,
        node: &SnapshotNode,
        reads: &[GraphResource],
        attachment: &Attachment,
        bounds: RenderRect,
        submit_after: bool,
    ) -> Result<bool, RenderFailure> {
        let Some(previous) = self.passes.last() else {
            return Ok(false);
        };
        if previous.attachment.as_ref() != Some(attachment)
            || !matches!(previous.kind, PassKind::Draw(_))
        {
            return Ok(false);
        }
        let index = self.passes.len() - 1;
        let previous = &mut self.passes[index];
        debug_assert_eq!(previous.end, self.versions.len());
        let written = self.versions[previous.write_start];
        debug_assert_eq!(written.resource, attachment.resource);
        let next_version = written
            .version
            .checked_add(1)
            .ok_or_else(|| invalid("graph content version exhausted"))?;
        // Adjacent leaf draws only write this attachment. Their input
        // identities and versions are immutable across the run; preserve
        // all external dependencies and every draw's original order.
        for &resource in reads {
            if resource == attachment.resource {
                continue;
            }
            let state = self.states.entry(resource).or_default();
            if state.readers.last() == Some(&index) {
                continue;
            }
            state.readers.push(index);
            self.versions.push(Version {
                resource,
                version: state.version,
            });
            if let Some(writer) = state.writer
                && let Err(position) = previous.dependencies.binary_search(&writer)
            {
                previous.dependencies.insert(position, writer);
            }
        }
        previous.end = self.versions.len();
        self.states.get_mut(&attachment.resource).unwrap().version = next_version;
        self.versions[previous.write_start].version = next_version;
        let x = previous.bounds.x.min(bounds.x);
        let y = previous.bounds.y.min(bounds.y);
        let right = previous
            .bounds
            .x
            .checked_add(previous.bounds.width)
            .zip(bounds.x.checked_add(bounds.width))
            .map(|(a, b)| a.max(b))
            .ok_or_else(|| invalid("draw bounds overflow"))?;
        let bottom = previous
            .bounds
            .y
            .checked_add(previous.bounds.height)
            .zip(bounds.y.checked_add(bounds.height))
            .map(|(a, b)| a.max(b))
            .ok_or_else(|| invalid("draw bounds overflow"))?;
        previous.bounds = RenderRect {
            x,
            y,
            width: right - x,
            height: bottom - y,
        };
        previous.submit_after = submit_after;
        let PassKind::Draw(previous_nodes) = &mut previous.kind else {
            unreachable!()
        };
        previous_nodes.push(node.clone());
        Ok(true)
    }
    fn add(
        &mut self,
        kind: PassKind,
        reads: &[GraphResource],
        writes: &[GraphResource],
        attachment: Option<Attachment>,
        bounds: RenderRect,
        submit_after: bool,
    ) -> Result<usize, RenderFailure> {
        let index = self.passes.len();
        let mut dependencies = smallvec::SmallVec::new();
        // Never material-sort independent Flash commands. The hazard edges are
        // recorded separately so later merging cannot erase a WAR or WAW edge.
        if index != 0 {
            dependencies.push(index - 1);
        }
        let write_start = self.versions.len();
        // Determine every output before mutating hazard state. A pass may
        // read and overwrite the same resource, or fail on a later output.
        for &resource in writes {
            if self.versions[write_start..]
                .iter()
                .any(|v| v.resource == resource)
            {
                continue;
            }
            let old_version = self.states.get(&resource).map_or(0, |s| s.version);
            let Some(version) = old_version.checked_add(1) else {
                self.versions.truncate(write_start);
                return Err(invalid("graph content version exhausted"));
            };
            self.versions.push(Version { resource, version });
        }
        let read_start = self.versions.len();
        for &resource in reads {
            if self.versions[read_start..]
                .iter()
                .any(|v| v.resource == resource)
            {
                continue;
            }
            let state = self.states.entry(resource).or_default();
            if let Some(writer) = state.writer {
                dependencies.push(writer);
            }
            state.readers.push(index);
            self.versions.push(Version {
                resource,
                version: state.version,
            });
        }
        for output in &self.versions[write_start..read_start] {
            let state = self.states.entry(output.resource).or_default();
            if let Some(writer) = state.writer {
                dependencies.push(writer);
            }
            dependencies.extend(state.readers.drain(..).filter(|reader| *reader != index));
            state.version = output.version;
            state.writer = Some(index);
        }
        dependencies.sort_unstable();
        dependencies.dedup();
        self.passes.push(Pass {
            kind,
            write_start,
            read_start,
            end: self.versions.len(),
            dependencies,
            attachment,
            bounds,
            submit_after,
        });
        Ok(index)
    }
    fn list(
        &mut self,
        commands: &[SnapshotNode],
        target: GraphResource,
        bounds: RenderRect,
        samples: u32,
        load: Load,
        ancestor: Option<GraphResource>,
    ) -> Result<(), RenderFailure> {
        let stencil = GraphResource::Stencil(self.next_stencil);
        self.next_stencil = self
            .next_stencil
            .checked_add(1)
            .ok_or_else(|| invalid("too many stencil attachments"))?;
        let mut attachment = Attachment {
            resource: target,
            bounds,
            load,
            store: true,
            samples,
            resolve: samples > 1,
            stencil: None,
            stencil_depth: 0,
        };
        if matches!(load, Load::Clear(_)) {
            self.add(
                PassKind::Clear,
                &[],
                &[target],
                Some(attachment.clone()),
                bounds,
                true,
            )?;
        }
        attachment.load = Load::Load;
        self.commands_in(commands, &mut attachment, stencil, ancestor)?;
        if attachment.stencil_depth != 0 {
            return Err(invalid("unbalanced mask commands"));
        }
        Ok(())
    }
    fn commands_in(
        &mut self,
        commands: &[SnapshotNode],
        attachment: &mut Attachment,
        stencil: GraphResource,
        ancestor: Option<GraphResource>,
    ) -> Result<(), RenderFailure> {
        for node in commands {
            let clipped = node.region.clip(attachment.bounds);
            if !matches!(
                node.command,
                SnapshotCommand::Mask(_) | SnapshotCommand::Shared(_)
            ) && clipped.is_none()
            {
                continue;
            }
            let target = attachment.resource;
            let mut reads = smallvec::SmallVec::<[GraphResource; 4]>::new();
            let mut writes = smallvec::SmallVec::<[GraphResource; 1]>::new();
            reads.push(target);
            writes.push(target);
            let mut bounds = clipped.unwrap_or(attachment.bounds);
            let kind = match &node.command {
                SnapshotCommand::Shared(children) => {
                    self.commands_in(children, attachment, stencil, ancestor)?;
                    continue;
                }
                SnapshotCommand::Mask(command) => {
                    match command {
                        MaskCommand::Push => {
                            attachment.stencil_depth = attachment
                                .stencil_depth
                                .checked_add(1)
                                .ok_or_else(|| invalid("stencil depth overflow"))?
                        }
                        MaskCommand::Pop => {
                            attachment.stencil_depth = attachment
                                .stencil_depth
                                .checked_sub(1)
                                .ok_or_else(|| invalid("mask pop without push"))?
                        }
                        _ if attachment.stencil_depth == 0 => {
                            return Err(invalid("mask phase without push"));
                        }
                        _ => {}
                    }
                    attachment.stencil = Some(stencil);
                    self.textures.entry(stencil).or_insert(TextureKey {
                        width: attachment.bounds.width,
                        height: attachment.bounds.height,
                        samples: attachment.samples,
                        format: wgpu::TextureFormat::Stencil8,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    });
                    reads.clear();
                    reads.push(stencil);
                    writes.clear();
                    writes.push(stencil);
                    Some(PassKind::Mask(*command))
                }
                SnapshotCommand::Blend { children, mode } => {
                    self.direct = false;
                    // Ancestor-layer and custom-shader sampling cannot be bounded
                    // from the foreground's rectangle alone.
                    if matches!(
                        mode,
                        SnapshotBlend::Shader(_)
                            | SnapshotBlend::Builtin(BlendMode::Alpha | BlendMode::Erase)
                    ) || samples_ancestor(children)
                    {
                        bounds = attachment.bounds;
                    }
                    let foreground = self.temporary(bounds, attachment.samples)?;
                    let layer = if matches!(mode, SnapshotBlend::Builtin(BlendMode::Layer)) {
                        Some(foreground)
                    } else {
                        ancestor
                    };
                    self.list(
                        children,
                        foreground,
                        bounds,
                        attachment.samples,
                        Load::Clear(Color::TRANSPARENT),
                        layer,
                    )?;
                    reads.push(foreground);
                    match mode {
                        SnapshotBlend::Shader(shader) => {
                            reads.push(GraphResource::External(shader.key))
                        }
                        SnapshotBlend::Builtin(BlendMode::Alpha | BlendMode::Erase) => {
                            if let Some(layer) = ancestor {
                                reads.push(layer);
                            }
                        }
                        _ => {}
                    }
                    Some(PassKind::Blend(mode.clone()))
                }
                SnapshotCommand::AlphaMask { maskee, mask } => {
                    self.direct = false;
                    if samples_ancestor(maskee) || samples_ancestor(mask) {
                        bounds = attachment.bounds;
                    }
                    let content = self.temporary(bounds, attachment.samples)?;
                    let mask_target = self.temporary(bounds, attachment.samples)?;
                    self.list(
                        maskee,
                        content,
                        bounds,
                        attachment.samples,
                        Load::Clear(Color::TRANSPARENT),
                        ancestor,
                    )?;
                    self.list(
                        mask,
                        mask_target,
                        bounds,
                        attachment.samples,
                        Load::Clear(Color::TRANSPARENT),
                        ancestor,
                    )?;
                    reads.extend([content, mask_target]);
                    Some(PassKind::AlphaMask)
                }
                SnapshotCommand::Bitmap { resource, .. }
                | SnapshotCommand::Shape { resource, .. } => {
                    reads.push(GraphResource::External(resource.key));
                    if let Some(inputs) = self.shape_inputs.get(&resource.key) {
                        reads.extend(inputs.iter().map(|r| GraphResource::External(r.key)));
                    }
                    None
                }
                SnapshotCommand::Stage3D { resource, .. } => {
                    reads.push(GraphResource::External(resource.key));
                    Some(PassKind::Opaque(node.clone()))
                }
                _ => None,
            };
            if attachment.stencil.is_some() {
                reads.push(stencil);
            }
            let kind = if let Some(kind) = kind {
                kind
            } else {
                // Append directly to an adjacent draw pass. Avoid materializing
                // and then cloning a second large PassKind for every leaf.
                if self.append_draw(
                    node,
                    &reads,
                    attachment,
                    bounds,
                    attachment.stencil_depth == 0,
                )? {
                    continue;
                }
                PassKind::Draw(smallvec::smallvec![node.clone()])
            };
            self.add(
                kind,
                &reads,
                &writes,
                Some(attachment.clone()),
                bounds,
                attachment.stencil_depth == 0,
            )?;
        }
        Ok(())
    }
    pub fn copy(
        &mut self,
        source: GraphResource,
        destination: GraphResource,
        bounds: RenderRect,
    ) -> Result<usize, RenderFailure> {
        self.copy_region(source, destination, bounds, bounds)
    }
    pub fn copy_region(
        &mut self,
        source: GraphResource,
        destination: GraphResource,
        source_bounds: RenderRect,
        destination_bounds: RenderRect,
    ) -> Result<usize, RenderFailure> {
        if source_bounds.width != destination_bounds.width
            || source_bounds.height != destination_bounds.height
            || source_bounds.width == 0
            || source_bounds.height == 0
        {
            return Err(invalid("invalid graph copy extents"));
        }
        self.add(
            PassKind::Copy { source_bounds },
            &[source],
            &[destination],
            None,
            destination_bounds,
            true,
        )
    }
    pub fn readback(
        &mut self,
        source: GraphResource,
        bounds: RenderRect,
    ) -> Result<usize, RenderFailure> {
        self.add(PassKind::Readback, &[source], &[], None, bounds, true)
    }
    pub fn lifetimes(&self) -> Vec<Lifetime> {
        let mut slots = HashMap::default();
        let mut lives: Vec<Lifetime> = Vec::new();
        for (index, pass) in self.passes.iter().enumerate() {
            for version in pass
                .reads(&self.versions)
                .iter()
                .chain(pass.writes(&self.versions))
            {
                let slot = *slots.entry(version.resource).or_insert_with(|| {
                    let key = self.textures.get(&version.resource).copied();
                    lives.push(Lifetime {
                        resource: version.resource,
                        first: index,
                        last: index,
                        key,
                        bytes: key.and_then(|k| k.bytes().ok()).unwrap_or(0),
                    });
                    lives.len() - 1
                });
                lives[slot].last = index;
            }
        }
        lives
    }
    pub fn peak_temporary_bytes(&self) -> Result<u64, RenderFailure> {
        let lives = self.lifetimes();
        let mut peak = 0;
        for index in 0..self.passes.len() {
            let bytes = lives
                .iter()
                .filter(|l| l.first <= index && l.last >= index)
                .try_fold(0u64, |sum, life| {
                    sum.checked_add(life.bytes)
                        .ok_or_else(|| invalid("graph live bytes overflow"))
                })?;
            peak = peak.max(bytes);
        }
        Ok(peak)
    }
}
fn samples_ancestor(commands: &[SnapshotNode]) -> bool {
    commands.iter().any(|node| match &node.command {
        SnapshotCommand::Blend {
            mode: SnapshotBlend::Builtin(BlendMode::Alpha | BlendMode::Erase),
            ..
        } => true,
        SnapshotCommand::Blend { children, .. } | SnapshotCommand::Shared(children) => {
            samples_ancestor(children)
        }
        SnapshotCommand::AlphaMask { maskee, mask } => {
            samples_ancestor(maskee) || samples_ancestor(mask)
        }
        _ => false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render_snapshot::{MaskCommand, SnapshotBlend, SnapshotCommand, SnapshotNode};
    use ruffle_render::{matrix::Matrix, region::RenderRegion};
    use std::sync::Arc;
    use swf::{BlendMode, Color};

    fn rect() -> SnapshotNode {
        SnapshotNode {
            command: SnapshotCommand::Rect {
                color: Color::RED,
                matrix: Matrix::IDENTITY,
            },
            region: RenderRegion::Finite([3.0, 5.0, 11.0, 13.0]),
        }
    }
    fn viewport() -> RenderRect {
        RenderRect {
            x: 0,
            y: 0,
            width: 32,
            height: 32,
        }
    }

    #[test]
    fn short_pass_dependencies_stay_inline_and_wide_dependencies_keep_all_writers() {
        let mut graph = PassGraph::default();
        let inputs = [0, 1, 2, 3, 4, 5].map(GraphResource::Temporary);
        for input in inputs {
            graph
                .add(PassKind::Clear, &[], &[input], None, viewport(), false)
                .unwrap();
        }
        let joined = graph
            .add(PassKind::Readback, &inputs, &[], None, viewport(), false)
            .unwrap();
        assert_eq!(
            graph.passes[joined].dependencies.as_slice(),
            &[0, 1, 2, 3, 4, 5]
        );
        let short = &graph.passes[1].dependencies;
        assert_eq!(short.as_slice(), &[0]);
        assert!(
            !short.spilled(),
            "a single predecessor should be stored inline"
        );
    }

    #[test]
    fn deduplicated_pass_versions_share_contiguous_storage() {
        let mut graph = PassGraph::default();
        let a = GraphResource::Temporary(0);
        let b = GraphResource::Temporary(1);
        for _ in 0..32 {
            graph
                .add(
                    PassKind::Clear,
                    &[a, b, a],
                    &[b, a, b],
                    None,
                    viewport(),
                    false,
                )
                .unwrap();
        }
        let mut addresses = Vec::new();
        for (i, pass) in graph.passes.iter().enumerate() {
            let reads = pass.reads(&graph.versions);
            let writes = pass.writes(&graph.versions);
            assert_eq!(
                reads,
                [a, b].map(|resource| Version {
                    resource,
                    version: i as u64
                })
            );
            assert_eq!(
                writes,
                [b, a].map(|resource| Version {
                    resource,
                    version: i as u64 + 1
                })
            );
            addresses.extend(
                reads
                    .iter()
                    .chain(writes)
                    .map(|v| std::ptr::from_ref(v).addr()),
            );
        }
        addresses.sort_unstable();
        assert!(
            addresses
                .windows(2)
                .all(|p| p[1] - p[0] == size_of::<Version>()),
            "short resource version lists still allocate separately"
        );
    }

    #[test]
    fn a_rejected_version_cannot_publish_a_partial_write_or_reader() {
        let mut graph = PassGraph::default();
        let a = GraphResource::Temporary(0);
        let exhausted = GraphResource::Temporary(1);
        graph.states.entry(exhausted).or_default().version = u64::MAX;
        assert!(
            graph
                .add(
                    PassKind::Clear,
                    &[a],
                    &[a, exhausted],
                    None,
                    viewport(),
                    false
                )
                .is_err()
        );
        assert!(graph.passes.is_empty());
        let read = graph.readback(a, viewport()).unwrap();
        assert_eq!(
            graph.passes[read].reads(&graph.versions)[0].version,
            0,
            "rejected pass changed the resource"
        );
        assert!(graph.passes[read].dependencies.is_empty());
    }

    #[test]
    fn appended_draw_inputs_keep_the_target_version_from_before_the_run() {
        let resources = [2, 5, 7].map(|id| ResourceVersion {
            key: ResourceKey::Recipe {
                device: 1,
                owner: crate::gpu_runtime::ResourceOwner::new(
                    crate::gpu_runtime::OwnerKind::Scene,
                    id,
                ),
            },
            version: id + 10,
        });
        let snapshot = RenderSnapshot {
            commands: [resources[0], resources[1], resources[0], resources[2]]
                .map(|resource| SnapshotNode {
                    command: SnapshotCommand::Shape {
                        resource,
                        transform: Default::default(),
                    },
                    region: RenderRegion::Full,
                })
                .into(),
            recipes: resources
                .into_iter()
                .map(ResourceRecipe::Resident)
                .collect(),
        };
        let mut graph =
            PassGraph::compile(&snapshot, viewport(), 1, Load::Clear(Color::BLACK)).unwrap();
        let read = graph.readback(GraphResource::Output, viewport()).unwrap();
        assert_eq!(read, 2);
        let draw = &graph.passes[1];
        let (target, inputs) = draw.reads(&graph.versions).split_first().unwrap();
        assert_eq!(
            *target,
            Version {
                resource: GraphResource::Output,
                version: 1
            }
        );
        assert_eq!(
            inputs,
            resources.map(|r| Version {
                resource: GraphResource::External(r.key),
                version: r.version
            })
        );
        assert_eq!(
            draw.writes(&graph.versions),
            graph.passes[read].reads(&graph.versions)
        );
        assert_eq!(draw.writes(&graph.versions)[0].version, 5);
    }

    #[test]
    fn filter_chain_reads_the_draw_and_each_previous_filtered_version_once() {
        use ruffle_render::filters::Filter;
        let snapshot = RenderSnapshot {
            commands: Arc::from([rect()]),
            recipes: vec![],
        };
        let mut graph =
            PassGraph::compile(&snapshot, viewport(), 4, Load::Clear(Color::BLACK)).unwrap();
        let draw_passes = graph.passes.len();
        let drawn = graph.passes.last().unwrap().writes(&graph.versions)[0];
        let filters = [
            Filter::BlurFilter(swf::BlurFilter {
                blur_x: swf::Fixed16::from_f32(5.0),
                blur_y: swf::Fixed16::ONE,
                flags: swf::BlurFilterFlags::from_passes(1),
            }),
            Filter::default(),
            Filter::default(),
        ];
        let plan = graph
            .take_filter_chain(&filters, viewport(), wgpu::TextureFormat::Rgba8Unorm, 4)
            .unwrap();
        assert_eq!(graph.passes.len(), draw_passes);
        assert_eq!(plan.first, draw_passes);
        assert_eq!(plan.source, drawn);
        assert_eq!(plan.passes.len(), 2);
        assert!(matches!(
            plan.passes[0].kind,
            PassKind::Filter {
                step: FilterStep::Single(0),
                compute: false
            }
        ));
        assert!(
            matches!(&plan.passes[1].kind, PassKind::Filter { step: FilterStep::Pointwise(r), compute: true } if *r == (1..3))
        );
        assert!(
            graph.textures[&plan.passes[1].writes(&plan.versions)[0].resource]
                .usage
                .contains(wgpu::TextureUsages::STORAGE_BINDING)
        );
        let mut previous = drawn;
        for (index, pass) in plan.passes.iter().enumerate() {
            assert_eq!(pass.reads(&plan.versions), [previous]);
            assert_eq!(pass.dependencies.as_slice(), &[draw_passes + index - 1]);
            let writes = pass.writes(&plan.versions);
            assert_eq!(writes.len(), 1);
            assert_ne!(writes[0].resource, previous.resource);
            assert_eq!(graph.textures[&writes[0].resource].samples, 1);
            previous = writes[0];
        }
    }

    #[test]
    fn adjacent_draws_share_pass_metadata_without_crossing_opaque_or_mask_boundaries() {
        let resource = ResourceVersion {
            key: ResourceKey::Recipe {
                device: 1,
                owner: crate::gpu_runtime::ResourceOwner::new(
                    crate::gpu_runtime::OwnerKind::Scene,
                    1,
                ),
            },
            version: 1,
        };
        let mask = |command| SnapshotNode {
            command: SnapshotCommand::Mask(command),
            region: RenderRegion::Empty,
        };
        let opaque = SnapshotNode {
            command: SnapshotCommand::Stage3D {
                resource,
                transform: Default::default(),
            },
            region: RenderRegion::Full,
        };
        let snapshot = RenderSnapshot {
            commands: Arc::from([
                rect(),
                rect(),
                opaque,
                rect(),
                rect(),
                mask(MaskCommand::Push),
                rect(),
                rect(),
                mask(MaskCommand::Activate),
                rect(),
                rect(),
                mask(MaskCommand::Deactivate),
                rect(),
                rect(),
                mask(MaskCommand::Pop),
                rect(),
                rect(),
            ]),
            recipes: vec![ResourceRecipe::Resident(resource)],
        };
        let mut graph =
            PassGraph::compile(&snapshot, viewport(), 4, Load::Clear(Color::BLACK)).unwrap();
        let kinds: Vec<_> = graph
            .passes
            .iter()
            .map(|pass| match pass.kind {
                PassKind::Clear => "clear",
                PassKind::Draw(_) => "draw",
                PassKind::Opaque(_) => "opaque",
                PassKind::Mask(_) => "mask",
                _ => panic!("unexpected pass kind"),
            })
            .collect();
        assert_eq!(
            kinds,
            [
                "clear", "draw", "opaque", "draw", "mask", "draw", "mask", "draw", "mask", "draw",
                "mask", "draw"
            ]
        );
        let last_draw = graph.passes.len() - 1;
        let read = graph.readback(GraphResource::Output, viewport()).unwrap();
        assert!(graph.passes[read].dependencies.contains(&last_draw));
        // Clear + twelve ordered leaf draws + one opaque draw all write output.
        assert_eq!(graph.passes[read].reads(&graph.versions)[0].version, 14);
        assert!(
            graph
                .passes
                .iter()
                .enumerate()
                .all(|(index, pass)| pass.dependencies.iter().all(|&previous| previous < index))
        );
    }

    #[test]
    fn pass_graph_nested_masks_keep_order_and_temporary_lifetimes() {
        let mask = |command| SnapshotNode {
            command: SnapshotCommand::Mask(command),
            region: RenderRegion::Empty,
        };
        let blend = SnapshotNode {
            command: SnapshotCommand::Blend {
                children: Arc::from([rect()]),
                mode: SnapshotBlend::Builtin(BlendMode::Multiply),
            },
            region: RenderRegion::Finite([3.0, 5.0, 11.0, 13.0]),
        };
        let commands = Arc::from([
            mask(MaskCommand::Push),
            rect(),
            mask(MaskCommand::Activate),
            SnapshotNode {
                command: SnapshotCommand::AlphaMask {
                    maskee: Arc::from([blend]),
                    mask: Arc::from([rect()]),
                },
                region: RenderRegion::Finite([3.0, 5.0, 11.0, 13.0]),
            },
            mask(MaskCommand::Deactivate),
            rect(),
            mask(MaskCommand::Pop),
        ]);
        let snapshot = RenderSnapshot {
            commands,
            recipes: vec![],
        };
        let mut graph =
            PassGraph::compile(&snapshot, viewport(), 4, Load::Clear(Color::BLACK)).unwrap();
        let last_write = graph.passes.len() - 1;
        let read = graph.readback(GraphResource::Output, viewport()).unwrap();
        assert!(graph.passes[read].dependencies.contains(&last_write));
        assert!(
            graph
                .passes
                .iter()
                .enumerate()
                .all(|(i, pass)| pass.dependencies.iter().all(|p| *p < i))
        );
        assert!(
            graph
                .passes
                .iter()
                .any(|p| matches!(p.kind, PassKind::AlphaMask)
                    && p.attachment.as_ref().unwrap().stencil_depth == 1)
        );
        let mut temporaries: Vec<_> = graph
            .lifetimes()
            .into_iter()
            .filter(|l| matches!(l.resource, GraphResource::Temporary(_)))
            .collect();
        temporaries.sort_by_key(|l| l.first);
        assert_eq!(temporaries.len(), 3);
        // The two inputs of the alpha mask coexist through its compositing pass.
        assert!(!temporaries[0].can_alias(&temporaries[2]));
        assert!(
            graph
                .passes
                .iter()
                .filter_map(|p| p.attachment.as_ref())
                .any(|a| a.bounds
                    == RenderRect {
                        x: 3,
                        y: 5,
                        width: 8,
                        height: 8
                    })
        );
        assert!(!graph.direct_attachment());
    }

    #[test]
    fn pass_graph_copy_readback_write_tracks_raw_war_and_waw() {
        let snapshot = RenderSnapshot {
            commands: Arc::from([]),
            recipes: vec![],
        };
        let mut graph =
            PassGraph::compile(&snapshot, viewport(), 1, Load::Clear(Color::BLACK)).unwrap();
        let temporary = graph.temporary(viewport(), 1).unwrap();
        let copy = graph
            .copy(GraphResource::Output, temporary, viewport())
            .unwrap();
        let read = graph.readback(temporary, viewport()).unwrap();
        let overwrite = graph
            .copy(GraphResource::Output, temporary, viewport())
            .unwrap();
        assert!(graph.passes[overwrite].dependencies.contains(&copy));
        assert!(graph.passes[overwrite].dependencies.contains(&read));
        assert_eq!(graph.passes[copy].writes(&graph.versions)[0].version, 1);
        assert_eq!(
            graph.passes[overwrite].writes(&graph.versions)[0].version,
            2
        );
        assert_eq!(graph.passes[read].reads(&graph.versions)[0].version, 1);
        let life = graph
            .lifetimes()
            .into_iter()
            .find(|l| l.resource == temporary)
            .unwrap();
        assert_eq!((life.first, life.last, life.bytes), (copy, overwrite, 4096));
    }

    #[test]
    fn pass_graph_only_exact_disjoint_temporaries_alias() {
        let snapshot = RenderSnapshot {
            commands: Arc::from([]),
            recipes: vec![],
        };
        let mut graph =
            PassGraph::compile(&snapshot, viewport(), 1, Load::Clear(Color::BLACK)).unwrap();
        let a = graph.temporary(viewport(), 1).unwrap();
        let b = graph.temporary(viewport(), 1).unwrap();
        graph.copy(GraphResource::Output, a, viewport()).unwrap();
        graph.readback(a, viewport()).unwrap();
        graph.copy(GraphResource::Output, b, viewport()).unwrap();
        let lifetimes = graph.lifetimes();
        let a = lifetimes.iter().find(|l| l.resource == a).unwrap();
        let b = lifetimes.iter().find(|l| l.resource == b).unwrap();
        assert!(a.can_alias(b));
        assert_eq!(graph.peak_temporary_bytes().unwrap(), 4096);
    }
}

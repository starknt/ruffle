//! Main-thread lowering of an immutable graph. Only this boundary reattaches
//! backend handles; preparation workers never receive them.
use crate::gpu_runtime::{RenderFailure, RenderFailureKind};
use crate::pass_graph::{GraphResource, Load, PassGraph, PassKind};
use crate::render_snapshot::{MaskCommand, PreparedSnapshot};
use fnv::FnvHashMap as HashMap;
use ruffle_render::{
    commands::{Command, CommandList},
    region::RenderRect,
};

/// Native lowering retains graph-selected origins and lifetime costs through
/// nested composition; the surface never recaptures a display command list.
pub struct PlannedCommand {
    pub op: PlannedOp,
    pub region: ruffle_render::region::RenderRegion,
    pub transient_bytes: u64,
    pub inputs: usize,
    reads_layer: bool,
}
pub enum PlannedOp {
    Leaf(Command),
    Blend(
        PlannedList,
        ruffle_render::commands::RenderBlendMode,
        RenderRect,
    ),
    AlphaMask(PlannedList, PlannedList, RenderRect),
}
#[derive(Default)]
pub struct PlannedList {
    commands: Vec<PlannedCommand>,
    region: ruffle_render::region::RenderRegion,
    transient_bytes: u64,
    inputs: usize,
    reads_layer: bool,
}
impl PlannedList {
    pub fn from_resident_draws(list: CommandList, bounds: RenderRect) -> Self {
        let mut plan = Self::default();
        plan.commands.reserve(list.iter().len());
        for command in list.into_commands() {
            let region = command.region();
            if region.clip(bounds).is_some() {
                plan.push(PlannedCommand {
                    op: PlannedOp::Leaf(command),
                    region,
                    transient_bytes: 0,
                    inputs: 0,
                    reads_layer: false,
                });
            }
        }
        plan
    }
    pub fn push(&mut self, command: PlannedCommand) {
        self.region = self.region.union(command.region);
        self.transient_bytes = self.transient_bytes.saturating_add(command.transient_bytes);
        self.inputs = self.inputs.saturating_add(command.inputs);
        self.reads_layer |= command.reads_layer;
        self.commands.push(command);
    }
    pub fn region(&self) -> ruffle_render::region::RenderRegion {
        self.region
    }
    pub fn temporary_bytes(&self) -> u64 {
        self.transient_bytes
    }
    pub fn temporary_inputs(&self) -> usize {
        self.inputs
    }
    pub fn samples_ancestor_layer(&self) -> bool {
        self.reads_layer
    }
    pub fn into_commands(self) -> Vec<PlannedCommand> {
        self.commands
    }
    pub(super) fn commands(&self) -> &[PlannedCommand] {
        &self.commands
    }
    pub fn is_empty(&self) -> bool {
        self.commands.is_empty()
    }
    pub fn single_leaf(&self) -> Option<&Command> {
        match self.commands.as_slice() {
            [
                PlannedCommand {
                    op: PlannedOp::Leaf(command),
                    ..
                },
            ] => Some(command),
            _ => None,
        }
    }

    /// A single additive child drawn on a clear, equally bounded RGBA8 layer
    /// reproduces the resolved child texture. Keep the outer blend with the
    /// destination, and leave any ancestor-layer reads on their original path.
    pub fn remove_redundant_add_layers(mut self, output: RenderRect) -> Self {
        use ruffle_render::commands::RenderBlendMode;
        while matches!(
            self.commands.as_slice(),
            [PlannedCommand {
                op: PlannedOp::Blend(child, RenderBlendMode::Builtin(swf::BlendMode::Add), bounds),
                ..
            }] if !child.samples_ancestor_layer() && *bounds == output
        ) {
            let PlannedOp::Blend(child, _, _) = self.commands.pop().unwrap().op else {
                unreachable!()
            };
            self = child;
        }
        self
    }
}

/// A stage made entirely of already rasterized, pixel-aligned cache images
/// needs no uploads, temporary targets or geometry preparation for this frame.
pub enum SurfaceCommands {
    Graph(GraphEncoder),
    CachedBitmaps(CommandList),
    ResidentDraws(CommandList),
    /// Resident stage commands retain their original transforms and cached instance buffers.
    ViewportDraws(CommandList, ruffle_render::backend::ViewportDimensions),
}

impl SurfaceCommands {
    pub fn pixel_aligned_caches(commands: &CommandList, device: u64) -> bool {
        !commands.is_empty()
            && commands.iter().all(|cmd| {
                let Command::RenderBitmap {
                    bitmap,
                    transform,
                    pixel_snapping,
                    ..
                } = cmd
                else {
                    return false;
                };
                let mut matrix = transform.matrix;
                pixel_snapping.apply(&mut matrix);
                matrix.a == 1.0
                    && matrix.d == 1.0
                    && matrix.b == 0.0
                    && matrix.c == 0.0
                    && matrix.tx.to_pixels().fract() == 0.0
                    && matrix.ty.to_pixels().fract() == 0.0
                    && transform.tz == 0.0
                    && transform.perspective_projection.is_none()
                    && (&*bitmap.0 as &dyn std::any::Any)
                        .downcast_ref::<crate::bitmap_cache::CacheImage>()
                        .is_some_and(|cache| cache.is_resident_on(device))
            })
    }
}

pub struct GraphEncoder {
    pub graph: PassGraph,
    prepared: PreparedSnapshot,
}
impl GraphEncoder {
    pub fn prepare<T: crate::target::RenderTarget>(
        backend: &mut crate::backend::WgpuRenderBackend<T>,
        commands: CommandList,
        bounds: RenderRect,
        samples: u32,
        load: Load,
    ) -> Result<Self, RenderFailure> {
        let prepared = PreparedSnapshot::capture_for_device(
            &commands,
            Some(backend.descriptors.runtime.generation()),
        )?;
        Self::from_prepared(backend, prepared, bounds, samples, load)
    }
    pub fn from_prepared<T: crate::target::RenderTarget>(
        backend: &mut crate::backend::WgpuRenderBackend<T>,
        prepared: PreparedSnapshot,
        bounds: RenderRect,
        samples: u32,
        load: Load,
    ) -> Result<Self, RenderFailure> {
        let graph = prepared.prepare(backend, bounds, samples, load)?;
        Ok(Self { graph, prepared })
    }

    /// Reuse the validated mesh and bitmap bindings. Only replan the local
    /// attachment bounds, without recapturing VM handles or preparing uploads.
    pub(crate) fn commands_in(
        &self,
        bounds: RenderRect,
        samples: u32,
        load: Load,
    ) -> Result<PlannedList, RenderFailure> {
        let graph = PassGraph::compile(&self.prepared.snapshot, bounds, samples, load)?;
        self.lower(&graph)
    }

    /// Lower stable dependency scopes to the existing adjacent chunk builder.
    /// The builder retains ownership of stencil/ancestor-Layer raster semantics;
    /// no GC traversal or recapture occurs here.
    pub fn into_commands(self) -> Result<PlannedList, RenderFailure> {
        self.lower(&self.graph)
    }

    fn lower(&self, graph: &PassGraph) -> Result<PlannedList, RenderFailure> {
        let mut targets = HashMap::<GraphResource, PlannedList>::default();
        let invalid = || {
            RenderFailure::new(
                RenderFailureKind::Validation,
                "invalid graph target dependency",
            )
        };
        for (index, pass) in graph.passes.iter().enumerate() {
            if pass
                .dependencies
                .iter()
                .any(|dependency| *dependency >= index)
            {
                return Err(invalid());
            }
            let Some(attachment) = &pass.attachment else {
                match pass.kind {
                    PassKind::Upload(_) | PassKind::Prepare(_) => continue,
                    _ => return Err(invalid()),
                }
            };
            let mut region = ruffle_render::region::RenderRegion::Empty;
            let mut transient_bytes = 0u64;
            let mut inputs = 0;
            let mut reads_layer = false;
            let op = match &pass.kind {
                PassKind::Clear => {
                    targets.entry(attachment.resource).or_default();
                    continue;
                }
                PassKind::Draw(nodes) => {
                    let target = targets.entry(attachment.resource).or_default();
                    target.commands.reserve(nodes.len());
                    for node in nodes {
                        target.push(PlannedCommand {
                            op: PlannedOp::Leaf(self.prepared.leaf(node)?),
                            region: node.region,
                            transient_bytes: 0,
                            inputs: 0,
                            reads_layer: false,
                        });
                    }
                    continue;
                }
                PassKind::Opaque(node) => {
                    region = node.region;
                    PlannedOp::Leaf(self.prepared.leaf(node)?)
                }
                PassKind::Mask(mask) => PlannedOp::Leaf(match mask {
                    MaskCommand::Push => Command::PushMask,
                    MaskCommand::Activate => Command::ActivateMask,
                    MaskCommand::Deactivate => Command::DeactivateMask,
                    MaskCommand::Pop => Command::PopMask,
                }),
                PassKind::Blend(mode) => {
                    let input = pass
                        .reads(&graph.versions)
                        .iter()
                        .find(|r| {
                            r.resource != attachment.resource
                                && matches!(r.resource, GraphResource::Temporary(_))
                        })
                        .ok_or_else(invalid)?;
                    let children = targets.remove(&input.resource).ok_or_else(invalid)?;
                    reads_layer = children.samples_ancestor_layer()
                        || matches!(
                            mode,
                            crate::render_snapshot::SnapshotBlend::Builtin(
                                swf::BlendMode::Alpha | swf::BlendMode::Erase
                            )
                        );
                    transient_bytes = graph.texture_bytes(input.resource)?;
                    inputs = 1;
                    region = rect_region(pass.bounds);
                    PlannedOp::Blend(children, self.prepared.blend_mode(mode)?, pass.bounds)
                }
                PassKind::AlphaMask => {
                    let mut input_resources = pass.reads(&graph.versions).iter().filter(|r| {
                        r.resource != attachment.resource
                            && matches!(r.resource, GraphResource::Temporary(_))
                    });
                    let content = input_resources.next().ok_or_else(invalid)?.resource;
                    let mask = input_resources.next().ok_or_else(invalid)?.resource;
                    let content_commands = targets.remove(&content).ok_or_else(invalid)?;
                    let mask_commands = targets.remove(&mask).ok_or_else(invalid)?;
                    reads_layer = content_commands.samples_ancestor_layer()
                        || mask_commands.samples_ancestor_layer();
                    transient_bytes = graph
                        .texture_bytes(content)?
                        .saturating_add(graph.texture_bytes(mask)?);
                    inputs = 2;
                    region = rect_region(pass.bounds);
                    PlannedOp::AlphaMask(content_commands, mask_commands, pass.bounds)
                }
                _ => return Err(invalid()),
            };
            targets
                .entry(attachment.resource)
                .or_default()
                .push(PlannedCommand {
                    op,
                    region,
                    transient_bytes,
                    inputs,
                    reads_layer,
                });
        }
        let commands = targets.remove(&GraphResource::Output).unwrap_or_default();
        if !targets.is_empty() {
            return Err(invalid());
        }
        Ok(commands)
    }
}

fn rect_region(rect: RenderRect) -> ruffle_render::region::RenderRegion {
    ruffle_render::region::RenderRegion::Finite([
        f64::from(rect.x),
        f64::from(rect.y),
        f64::from(rect.x) + f64::from(rect.width),
        f64::from(rect.y) + f64::from(rect.height),
    ])
}

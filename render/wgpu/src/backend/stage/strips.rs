//! Bound transient MSAA storage for oversized cacheAsBitmap effects. All rows
//! are resolved before running the original, full-image filter chain.
use super::*;
use crate::graph_encoder::GraphEncoder;
use crate::render_snapshot::{SnapshotBlend, SnapshotCommand, SnapshotNode, bitmap_version};
use crate::surface::target::CommandTarget;
use ruffle_render::region::RenderRect;

fn local_raster(nodes: &[SnapshotNode]) -> bool {
    nodes.iter().all(|node| match &node.command {
        SnapshotCommand::Stage3D { .. }
        | SnapshotCommand::Blend {
            mode: SnapshotBlend::Shader(_),
            ..
        } => false,
        SnapshotCommand::Bitmap { transform, .. } | SnapshotCommand::Shape { transform, .. } => {
            transform.tz == 0.0 && transform.perspective_projection.is_none()
        }
        SnapshotCommand::Shared(nodes)
        | SnapshotCommand::Blend {
            children: nodes, ..
        } => local_raster(nodes),
        SnapshotCommand::AlphaMask { maskee, mask } => local_raster(maskee) && local_raster(mask),
        SnapshotCommand::BitmapRect { .. }
        | SnapshotCommand::Rect { .. }
        | SnapshotCommand::Line { .. }
        | SnapshotCommand::Mask(_) => true,
    })
}

pub(super) fn rows(
    prepared: &PreparedSnapshot,
    destination: &ruffle_render::bitmap::BitmapHandle,
    bounds: RenderRect,
    samples: u32,
    budget: crate::gpu_runtime::GpuBudgetConfig,
) -> Result<Option<u32>, RenderFailure> {
    let row = u64::from(bounds.width) * 4 * u64::from(samples);
    if samples <= 1
        || bounds.height <= 16
        || row * u64::from(bounds.height) <= budget.transient_watermark
        || prepared.bindings.reads(bitmap_version(destination)?)
        || !local_raster(&prepared.snapshot.commands)
    {
        return Ok(None);
    }
    // Leave room for the parent, a child and resolve buffers in the shared
    // pool. All three can then be reused in order within the same encoder.
    // Keep derivative quads together and avoid thousands of tiny passes if
    // the pool is disabled or the submission watermark is very small.
    let attachment = (budget.transient_watermark / 2).min(budget.idle_limit / 3);
    let rows = ((attachment / row) & !1).max(16) as u32;
    Ok((rows < bounds.height).then_some(rows))
}

impl<T: RenderTarget> WgpuRenderBackend<T> {
    pub(super) fn draw_cache_strips(
        &mut self,
        surface: &Surface,
        graph: GraphEncoder,
        bounds: RenderRect,
        rows: u32,
        mode: RenderTargetMode,
        clear: swf::Color,
    ) -> Result<CommandTarget, RenderFailure> {
        let color = mode.color().expect("cache raster always has a clear color");
        let size = wgpu::Extent3d {
            width: bounds.width,
            height: bounds.height,
            depth_or_array_layers: 1,
        };
        let output = CommandTarget::new(
            &self.descriptors,
            &mut self.offscreen_texture_pool,
            size,
            wgpu::TextureFormat::Rgba8Unorm,
            1,
            mode,
            self.active_frame.command_encoder.record(),
        )?;
        for offset in (0..bounds.height).step_by(rows as usize) {
            let height = rows.min(bounds.height - offset);
            let area = RenderRect {
                y: bounds.y + offset,
                height,
                ..bounds
            };
            let commands = graph.commands_in(
                area,
                surface.sample_count(),
                crate::pass_graph::Load::Clear(clear),
            )?;
            let strip = surface.cache_strip(offset, height);
            {
                let mut scope = self
                    .profiler
                    .scope("Draw CAB strip", self.active_frame.command_encoder.record());
                let target = strip.draw_commands(
                    RenderTargetMode::FreshWithColor(color),
                    &self.descriptors,
                    &self.meshes,
                    commands,
                    &mut self.active_frame.staging_belt,
                    &mut self.chunk_buffers,
                    &mut scope,
                    LayerRef::None,
                    &mut self.offscreen_texture_pool,
                )?;
                target.ensure_cleared(&mut scope);
                let mut destination = output.color_texture().as_image_copy();
                destination.origin.y = offset;
                scope.copy_texture_to_texture(
                    target.color_texture().as_image_copy(),
                    destination,
                    wgpu::Extent3d { height, ..size },
                );
                ruffle_render::profile::work(|w| {
                    w.offscreen_targets += 1;
                    w.cache_msaa_strips += 1;
                    w.copy_bytes += u64::from(bounds.width) * u64::from(height) * 4;
                });
            }
            // Release finished strips under the existing submission budget.
            // No per-strip device wait and no reuse by frame number.
            self.active_frame.maybe_flush(&self.descriptors)?;
        }
        output.mark_fully_copied();
        ruffle_render::profile::work(|w| w.cache_striped_redraws += 1);
        Ok(output)
    }
}

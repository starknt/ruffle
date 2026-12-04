use super::{RenderTarget, WgpuRenderBackend};
use crate::gpu_resources::try_sync_cell;
use crate::gpu_runtime::{RenderFailure, RenderFailureKind};
use crate::readback::ReadbackBuffer;
use crate::utils::BufferDimensions;
use ruffle_render::bitmap::{BitmapHandle, PixelGrid};

impl<T: RenderTarget> WgpuRenderBackend<T> {
    pub(super) fn gather_bitmap_grid(
        &mut self,
        handle: &BitmapHandle,
        grid: PixelGrid,
    ) -> Result<Option<Vec<u8>>, RenderFailure> {
        let descriptors = &self.descriptors;
        let device = &descriptors.device;
        descriptors.runtime.check_health()?;
        if !descriptors.bitmap_grid_enabled {
            return Ok(None);
        }
        let session = self.active_frame.operations.dependency();
        session.check_open()?;
        let bitmap = crate::as_texture(handle, device)?;
        let texture = &bitmap.texture;
        if texture.lease().id().device_generation() != descriptors.runtime.generation() {
            return Err(RenderFailure::new(
                RenderFailureKind::Validation,
                "bitmap grid belongs to another device",
            ));
        }
        bitmap
            .access
            .lock()
            .unwrap()
            .check_writer(&self.active_frame.operations)?;
        let [x, y] = grid.origin();
        let [width, height] = grid.size();
        if u64::from(x) + u64::from((width - 1) * grid.step()) >= u64::from(texture.width())
            || u64::from(y) + u64::from((height - 1) * grid.step()) >= u64::from(texture.height())
        {
            return Err(RenderFailure::new(
                RenderFailureKind::Validation,
                "bitmap grid extends outside the source",
            ));
        }
        if !matches!(
            texture.format(),
            wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Bgra8Unorm
        ) || texture.sample_count() != 1
            || !texture
                .usage()
                .contains(wgpu::TextureUsages::TEXTURE_BINDING)
        {
            return Ok(None);
        }

        let count = width * height;
        let bytes = u64::from(count) * 4;
        let dimensions = BufferDimensions::new(count as usize, 1, wgpu::TextureFormat::Rgba8Unorm);
        if !descriptors
            .runtime
            .optional_allocation_fits(bytes + dimensions.size() + 32, 8)
        {
            return Ok(None);
        }
        let _readback = ruffle_render::profile::time(ruffle_render::profile::Phase::Readback);
        let (pipeline, layout) = try_sync_cell(&descriptors.bitmap_grid_pipeline, || {
            let device = &descriptors.persistent_device;
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Bitmap grid gather"),
                source: wgpu::ShaderSource::Wgsl(
                    include_str!("../../shaders/bitmap_grid.wgsl").into(),
                ),
            })?;
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("Bitmap grid gather"),
                layout: None,
                module: &shader,
                entry_point: Some("gather"),
                compilation_options: Default::default(),
                cache: None,
            })?;
            let layout = pipeline.get_bind_group_layout(0)?;
            Ok::<_, RenderFailure>((pipeline, layout))
        })?;
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Bitmap grid coordinates"),
            contents: bytemuck::cast_slice(&[x, y, width, height, grid.step(), 0, 0, 0]),
            usage: wgpu::BufferUsages::UNIFORM,
        })?;
        let packed = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Packed bitmap texels"),
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })?;
        let binding = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Bitmap grid gather"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(bitmap.view()?),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: packed.as_entire_binding(),
                },
            ],
        })?;
        let staging = self
            .offscreen_buffer_pool
            .take(descriptors, dimensions.clone())?;
        self.active_frame.operations.record()?;
        let encoder = self.active_frame.encoder();
        encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Bitmap grid gather"),
                timestamp_writes: None,
            })
            .dispatch(pipeline, &binding, [width.div_ceil(8), height.div_ceil(8)]);
        encoder.copy_buffer_to_buffer(&packed, 0, &staging, 0, bytes);
        self.active_frame.submit_direct(descriptors)?;
        ruffle_render::profile::work(|w| w.submit_readback += 1);
        ruffle_render::profile::work(|work| work.bitmap_grid_dispatches += 1);
        let pixels =
            ReadbackBuffer::Pooled(staging).capture(device, &dimensions, None, |data, _| {
                data[..bytes as usize].to_vec()
            })?;
        session.check_open()?;
        Ok(Some(pixels))
    }
}

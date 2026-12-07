use crate::buffer_builder::BufferBuilder;
use crate::capabilities::AdapterProfile;
use crate::filters::{FilterVertex, Filters};
use crate::layouts::BindLayouts;
use crate::shaders::Shaders;
use crate::{BitmapSamplers, Pipelines, PosColorVertex, PosUvVertex, PosVertex};
use fnv::FnvHashMap;
use std::fmt::Debug;
use std::ops::Range;
use std::sync::{Arc, Mutex, OnceLock};
use wgpu::Backend;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FilterCacheWriteback {
    Draw,
    Transfer,
    FilterOutput,
}

impl FilterCacheWriteback {
    pub(crate) fn select(profile: AdapterProfile, setting: Option<&std::ffi::OsStr>) -> Self {
        match setting {
            None if profile == AdapterProfile::Rtx5060Laptop => Self::Transfer,
            Some(v) if v == "1" => Self::Transfer,
            Some(v) if v == "direct" => Self::FilterOutput,
            _ => Self::Draw,
        }
    }
}

pub struct Descriptors {
    _progress: Arc<crate::gpu_runtime::GpuProgress>,
    pub runtime: crate::gpu_runtime::GpuRuntime,
    pub wgpu_instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: crate::gpu_resources::Device,
    /// Only factories for storage retained by these shared descriptors use this owner.
    pub descriptor_owner: crate::gpu_runtime::ResourceOwner,
    pub(crate) persistent_device: crate::gpu_resources::Device,
    pub limits: wgpu::Limits,
    pub capabilities: crate::capabilities::NativeCapabilities,
    pub(crate) compute_filters: bool,
    pub(crate) bitmap_residency_policy: crate::bitmap_residency::ResidencyPolicy,
    pub(crate) filter_cache_writeback: FilterCacheWriteback,
    pub(crate) parallel_stage_encoding: bool,
    pub(crate) draw_filter_output: bool,
    pub backend: Backend,
    pub queue: crate::gpu_resources::Queue,
    pub bitmap_samplers: BitmapSamplers,
    pub bind_layouts: BindLayouts,
    pub quad: Quad,
    copy_pipeline:
        Mutex<FnvHashMap<(u32, wgpu::TextureFormat), crate::gpu_resources::RenderPipeline>>,
    pub shaders: Shaders,
    pub(crate) pbj_programs: crate::pixel_bender::Programs,
    pipelines: Mutex<FnvHashMap<(u32, wgpu::TextureFormat), Arc<Pipelines>>>,
    pub filters: Filters,
    pub(crate) bitmap_draw: crate::capabilities::BitmapDraw,
    pub(crate) bitmap_indirect: crate::surface::indirect::Pipeline,
    pub(crate) bitmap_grid_enabled: bool,
    pub(crate) bitmap_grid_pipeline: OnceLock<(
        crate::gpu_resources::ComputePipeline,
        crate::gpu_resources::BindGroupLayout,
    )>,
    pub(crate) bitmap_batches: crate::bitmap_batch::BitmapBatchCache,
    pub(crate) direct_bitmap_blends: Option<bool>,
    pub(crate) blend_rasters: Option<bool>,
    pub(crate) blend_inputs: OnceLock<Arc<crate::blend_inputs::BlendInputs>>,
    pub materials: crate::material_cache::MaterialCache,
}

impl Debug for Descriptors {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Descriptors")
    }
}

impl Descriptors {
    /// One startup pass on the measured threaded stage. Reuse the exact cells
    /// that drawing uses, without submitting any work or holding a renderer alive.
    pub fn prepare_interactive_stage(self: &Arc<Self>, samples: u32) {
        if AdapterProfile::for_adapter(&self.adapter.get_info()) != AdapterProfile::Rtx5060Laptop
            || samples != 4
            || self.device.pipeline_history_mode() == "consume"
            || std::env::var_os("RUFFLE_COLD_PIPELINES").is_some_and(|v| v != "1")
            || ![
                wgpu::TextureFormat::Rgba8Unorm,
                wgpu::TextureFormat::Bgra8Unorm,
            ]
            .into_iter()
            .all(|format| {
                crate::utils::stage_sample_count_supported(&self.adapter, format, samples)
            })
        {
            return;
        }
        let weak = Arc::downgrade(self);
        let _ = std::thread::Builder::new()
            .name("wgpu-stage-warm".into())
            .spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(350));
                let _ = Self::prepare_common_pipelines(&weak, samples, || {
                    std::thread::sleep(std::time::Duration::from_millis(90));
                    true
                });
            });
    }

    pub(crate) fn prepare_common_pipelines(
        weak: &std::sync::Weak<Self>,
        samples: u32,
        mut next: impl FnMut() -> bool,
    ) -> Result<(), crate::gpu_runtime::RenderFailure> {
        use crate::blend::TrivialBlend;
        use crate::surface::mask::MaskMode;
        use wgpu::TextureFormat::{Bgra8Unorm as Bgra, Rgba8Unorm as Rgba};

        // The filtered sources are single-sample. BitmapData uses BGRA and
        // the stage uses RGBA. No movie data or per-session bindings are kept.
        type Step = fn(&Descriptors, u32) -> Result<(), crate::gpu_runtime::RenderFailure>;
        const STEPS: &[Step] = &[
            |d, _| d.filters.blur.pipeline(d, 1, Rgba).map(|_| ()),
            |d, _| d.filters.glow.pipeline(d, 1, Rgba).map(|_| ()),
            |d, _| d.filters.bevel.pipeline(d, 1, Rgba).map(|_| ()),
            |d, s| {
                d.pipelines(s, Rgba)?
                    .color
                    .pipeline_for(MaskMode::DrawMaskStencil)
                    .map(|_| ())
            },
            |d, s| {
                d.pipelines(s, Rgba)?.bitmap[TrivialBlend::Normal]
                    .stencilless_pipeline()
                    .map(|_| ())
            },
            |d, s| {
                d.pipelines(s, Bgra)?.bitmap[TrivialBlend::Normal]
                    .pipeline_for(MaskMode::NoMask)
                    .map(|_| ())
            },
            |d, s| {
                d.pipelines(s, Rgba)?
                    .gradients
                    .stencilless_pipeline()
                    .map(|_| ())
            },
            |d, s| {
                d.pipelines(s, Bgra)?
                    .bitmap_batch
                    .pipeline_for(MaskMode::NoMask)
                    .map(|_| ())
            },
            |d, s| d.copy_pipeline(Bgra, s).map(|_| ()),
            |d, _| d.filters.color_matrix.pipeline(d, 1, Rgba).map(|_| ()),
        ];
        for step in STEPS {
            if !next() {
                break;
            }
            let Some(d) = weak.upgrade() else { break };
            d.persistent_device
                .speculative_pipeline(|| step(&d, samples))?;
        }
        Ok(())
    }

    pub fn bitmap_grid_enabled(&self) -> bool {
        self.bitmap_grid_enabled
    }

    pub fn bitmap_residency_name(&self) -> &'static str {
        self.bitmap_residency_policy.name()
    }

    /// Policy selected at device setup. Individual filters may require the draw fallback.
    pub fn filter_cache_writeback_name(&self) -> &'static str {
        match self.filter_cache_writeback {
            FilterCacheWriteback::Draw => "draw",
            FilterCacheWriteback::Transfer => "transfer",
            FilterCacheWriteback::FilterOutput => "direct",
        }
    }

    pub(crate) fn blend_cache(
        &self,
        repeated_tiles: bool,
    ) -> Option<&crate::blend_inputs::BlendInputs> {
        self.blend_rasters.unwrap_or(repeated_tiles).then(|| {
            self.blend_inputs
                .get_or_init(|| crate::blend_inputs::BlendInputs::new(self.runtime.scheduler()))
                .as_ref()
        })
    }
    pub fn new(
        instance: wgpu::Instance,
        adapter: wgpu::Adapter,
        device: wgpu::Device,
        queue: wgpu::Queue,
    ) -> Result<Self, crate::gpu_runtime::RenderFailure> {
        let runtime =
            crate::gpu_runtime::GpuRuntime::new(crate::gpu_runtime::GpuBudgetConfig::for_adapter(
                adapter.get_info().device_type,
                cfg!(target_os = "android"),
            ))?;
        runtime.install_device_callbacks(&device);
        Self::with_runtime(instance, adapter, device, queue, runtime)
    }

    /// Shared-device hosts install callbacks once, then use this constructor.
    pub fn with_runtime(
        instance: wgpu::Instance,
        adapter: wgpu::Adapter,
        device: wgpu::Device,
        queue: wgpu::Queue,
        runtime: crate::gpu_runtime::GpuRuntime,
    ) -> Result<Self, crate::gpu_runtime::RenderFailure> {
        let device = crate::gpu_resources::Device::new(device, queue, runtime);
        Self::with_profile(instance, adapter, device, AdapterProfile::Standard)
    }

    /// Reuse the native factory and weak resource index across shared host targets.
    pub fn with_device(
        instance: wgpu::Instance,
        adapter: wgpu::Adapter,
        device: crate::gpu_resources::Device,
    ) -> Result<Self, crate::gpu_runtime::RenderFailure> {
        let profile = AdapterProfile::for_adapter(&adapter.get_info());
        Self::with_profile(instance, adapter, device, profile)
    }

    fn with_profile(
        instance: wgpu::Instance,
        adapter: wgpu::Adapter,
        device: crate::gpu_resources::Device,
        profile: AdapterProfile,
    ) -> Result<Self, crate::gpu_runtime::RenderFailure> {
        let runtime = device.runtime().clone();
        runtime.check_health()?;
        let descriptor_owner = runtime.issue_owner(crate::gpu_runtime::OwnerKind::Renderer)?;
        let persistent_device = device.with_owner(descriptor_owner);
        let device = device.with_owner(runtime.issue_owner(crate::gpu_runtime::OwnerKind::Scene)?);
        let queue = device.queue();
        let limits = device.limits();
        device.configure_coverage(&adapter);
        let capabilities = crate::capabilities::NativeCapabilities::granted(&adapter, &device);
        use crate::capabilities::BitmapBindings;
        let bindings = match BitmapBindings::requested() {
            BitmapBindings::Array if BitmapBindings::supported(device.features(), &limits) => {
                BitmapBindings::Array
            }
            BitmapBindings::Layers
                if limits.max_texture_array_layers
                    >= crate::layouts::BITMAP_BATCH_TEXTURES as u32 =>
            {
                BitmapBindings::Layers
            }
            _ => BitmapBindings::Explicit,
        };
        let bind_layouts = BindLayouts::new(&persistent_device, bindings)?;
        let bitmap_samplers = BitmapSamplers::new(&persistent_device)?;
        let shaders = Shaders::new(&persistent_device, bindings)?;
        let quad = Quad::new(&persistent_device)?;
        let filters = Filters::new(&persistent_device)?;
        let backend = adapter.get_info().backend;

        runtime.check_health()?;
        let materials = crate::material_cache::MaterialCache::new(&runtime, 128);
        let bitmap_batches = crate::bitmap_batch::BitmapBatchCache::new(&runtime, bindings);
        Ok(Self {
            pbj_programs: Default::default(),
            _progress: runtime.progress_owner(&device)?,
            bitmap_draw: crate::capabilities::BitmapDraw::granted(&adapter, &device),
            bitmap_grid_enabled: crate::capabilities::bitmap_grid_requested(
                &adapter, &limits, profile,
            ),
            bitmap_grid_pipeline: Default::default(),
            bitmap_indirect: Default::default(),
            bitmap_batches,
            direct_bitmap_blends: std::env::var_os("RUFFLE_DIRECT_BITMAP_BLENDS").map(|v| v == "1"),
            blend_rasters: std::env::var_os("RUFFLE_BLEND_RASTERS").map(|v| v == "1"),
            blend_inputs: OnceLock::new(),
            materials,
            runtime,
            wgpu_instance: instance,
            adapter,
            device,
            descriptor_owner,
            persistent_device,
            limits,
            capabilities,
            compute_filters: capabilities.compute_rgba8
                && crate::capabilities::compute_filters_requested(),
            bitmap_residency_policy: crate::bitmap_residency::ResidencyPolicy::select(
                profile,
                std::env::var_os("RUFFLE_BITMAP_RESIDENCY").as_deref(),
            ),
            filter_cache_writeback: FilterCacheWriteback::select(
                profile,
                std::env::var_os("RUFFLE_FILTER_CACHE_TRANSFER").as_deref(),
            ),
            parallel_stage_encoding: profile == AdapterProfile::Rtx5060Laptop
                && std::env::var_os("RUFFLE_PARALLEL_STAGE_ENCODING").is_none_or(|v| v == "1"),
            draw_filter_output: std::env::var_os("RUFFLE_DRAW_FILTER_OUTPUT").as_deref()
                == Some("1".as_ref()),
            backend,
            queue,
            bitmap_samplers,
            bind_layouts,
            quad,
            copy_pipeline: Default::default(),
            shaders,
            pipelines: Default::default(),
            filters,
        })
    }

    pub fn cached_bind_group(
        &self,
        desc: &wgpu::BindGroupDescriptor<'_>,
    ) -> Result<crate::gpu_resources::BindGroup, crate::gpu_runtime::RenderFailure> {
        self.materials.get_or_create(&self.device, desc)
    }

    pub fn copy_pipeline(
        &self,
        format: wgpu::TextureFormat,
        msaa_sample_count: u32,
    ) -> Result<crate::gpu_resources::RenderPipeline, crate::gpu_runtime::RenderFailure> {
        let mut pipelines = self
            .copy_pipeline
            .lock()
            .expect("Pipelines should not be already locked");
        Ok(
            crate::gpu_resources::try_cached(&mut pipelines, (msaa_sample_count, format), || {
                let copy_texture_pipeline_layout = &self.persistent_device.create_pipeline_layout(
                    &wgpu::PipelineLayoutDescriptor {
                        label: create_debug_label!("Copy pipeline layout").as_deref(),
                        bind_group_layouts: &[None, None, Some(&self.bind_layouts.bitmap)],
                        immediate_size: 0,
                    },
                )?;
                self.persistent_device.create_render_pipeline_for(
                    crate::pipeline_profile::Family::Copy,
                    &wgpu::RenderPipelineDescriptor {
                        label: create_debug_label!("Copy pipeline").as_deref(),
                        layout: Some(copy_texture_pipeline_layout),
                        vertex: wgpu::VertexState {
                            module: &self.shaders.copy_shader,
                            entry_point: Some("main_vertex"),
                            buffers: &[],
                            compilation_options: Default::default(),
                        },
                        fragment: Some(wgpu::FragmentState {
                            module: &self.shaders.copy_shader,
                            entry_point: Some("main_fragment"),
                            targets: &[Some(wgpu::ColorTargetState {
                                format,
                                // All of our blending has been done by now, so we want
                                // to overwrite the target pixels without any blending
                                blend: Some(wgpu::BlendState::REPLACE),
                                write_mask: Default::default(),
                            })],
                            compilation_options: Default::default(),
                        }),
                        primitive: wgpu::PrimitiveState {
                            topology: wgpu::PrimitiveTopology::TriangleList,
                            strip_index_format: None,
                            front_face: wgpu::FrontFace::Ccw,
                            cull_mode: None,
                            polygon_mode: wgpu::PolygonMode::default(),
                            unclipped_depth: false,
                            conservative: false,
                        },
                        depth_stencil: None,
                        multisample: wgpu::MultisampleState {
                            count: msaa_sample_count,
                            mask: !0,
                            alpha_to_coverage_enabled: false,
                        },
                        multiview_mask: None,
                        cache: None,
                    },
                )
            })?
            .clone(),
        )
    }

    pub fn pipelines(
        &self,
        msaa_sample_count: u32,
        format: wgpu::TextureFormat,
    ) -> Result<Arc<Pipelines>, crate::gpu_runtime::RenderFailure> {
        let mut pipelines = self
            .pipelines
            .lock()
            .expect("Pipelines should not be already locked");
        Ok(
            crate::gpu_resources::try_cached(&mut pipelines, (msaa_sample_count, format), || {
                Ok::<_, crate::gpu_runtime::RenderFailure>(Arc::new(Pipelines::new(
                    &self.persistent_device,
                    &self.shaders,
                    format,
                    msaa_sample_count,
                    &self.bind_layouts,
                )?))
            })?
            .clone(),
        )
    }
}

pub struct Quad {
    pub vertex_buffer: crate::gpu_resources::Buffer,
    pub vertices_pos: Range<wgpu::BufferAddress>,
    pub vertices_pos_uv: Range<wgpu::BufferAddress>,
    pub vertices_pos_color: Range<wgpu::BufferAddress>,
    pub vertices_filter: Range<wgpu::BufferAddress>,
    pub index_buffer: crate::gpu_resources::Buffer,
    pub indices_quad: Range<u32>,
    pub indices_line: Range<u32>,
    pub indices_line_rect: Range<u32>,
    pub full_index_range: Range<wgpu::BufferAddress>,
}

impl Quad {
    pub fn new(
        device: &crate::gpu_resources::Device,
    ) -> Result<Self, crate::gpu_runtime::RenderFailure> {
        let mut vertex_buffer = BufferBuilder::new(&device.limits(), 0);
        let vertices_pos = vertex_buffer
            .add(&[
                PosVertex {
                    position: [0.0, 0.0],
                },
                PosVertex {
                    position: [1.0, 0.0],
                },
                PosVertex {
                    position: [1.0, 1.0],
                },
                PosVertex {
                    position: [0.0, 1.0],
                },
            ])
            .expect("Quad vertices must fit");
        let vertices_pos_uv = vertex_buffer
            .add(&[
                PosUvVertex {
                    position: [0.0, 0.0],
                    uv: [0.0, 0.0, 1.0],
                },
                PosUvVertex {
                    position: [1.0, 0.0],
                    uv: [1.0, 0.0, 1.0],
                },
                PosUvVertex {
                    position: [1.0, 1.0],
                    uv: [1.0, 1.0, 1.0],
                },
                PosUvVertex {
                    position: [0.0, 1.0],
                    uv: [0.0, 1.0, 1.0],
                },
            ])
            .expect("Quad vertices must fit");
        let vertices_pos_color = vertex_buffer
            .add(&[
                PosColorVertex {
                    position: [0.0, 0.0],
                    color: [1.0, 1.0, 1.0, 1.0],
                },
                PosColorVertex {
                    position: [1.0, 0.0],
                    color: [1.0, 1.0, 1.0, 1.0],
                },
                PosColorVertex {
                    position: [1.0, 1.0],
                    color: [1.0, 1.0, 1.0, 1.0],
                },
                PosColorVertex {
                    position: [0.0, 1.0],
                    color: [1.0, 1.0, 1.0, 1.0],
                },
            ])
            .expect("Quad vertices must fit");
        let filter_vertices = vertex_buffer
            .add(&[
                FilterVertex {
                    position: [0.0, 0.0],
                    uv: [0.0, 0.0],
                },
                FilterVertex {
                    position: [1.0, 0.0],
                    uv: [1.0, 0.0],
                },
                FilterVertex {
                    position: [1.0, 1.0],
                    uv: [1.0, 1.0],
                },
                FilterVertex {
                    position: [0.0, 1.0],
                    uv: [0.0, 1.0],
                },
            ])
            .expect("Filter vertices must fit");

        let vbo = vertex_buffer.finish(
            device,
            Some("Quad vertices".to_string()),
            wgpu::BufferUsages::VERTEX,
        )?;

        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Quad indices"),
            contents: bytemuck::cast_slice(&[0, 1, 2, 0, 2, 3, 0, 1, 2, 3, 0]),
            usage: wgpu::BufferUsages::INDEX,
        })?;
        let indices_quad = 0..6;
        let indices_line = 0..2;
        let indices_line_rect = 6..11;
        let full_index_range = 0..index_buffer.size();

        Ok(Self {
            vertex_buffer: vbo,
            vertices_pos,
            vertices_pos_uv,
            vertices_pos_color,
            vertices_filter: filter_vertices,
            index_buffer,
            indices_quad,
            indices_line,
            indices_line_rect,
            full_index_range,
        })
    }
}

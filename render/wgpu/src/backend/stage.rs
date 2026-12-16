//! Stage packets, reliable cache writes and submission to the reserved output.
use super::*;
use crate::buffer_pool::{AlwaysCompatible, PoolEntry};
use crate::render_snapshot::{FramePacket, PacketDraw, PreparedSnapshot, SnapshotBindings};

mod strips;

type SavedStage = PoolEntry<
    (
        crate::gpu_resources::Texture,
        crate::gpu_resources::TextureView,
    ),
    AlwaysCompatible,
>;

pub(super) struct PendingStage {
    key: PacketKey,
    draw: std::sync::Weak<Option<PacketDraw>>,
    content: StageContent,
}

enum StageContent {
    Live(SnapshotBindings),
    Encoded(SavedStage),
    Failed(RenderFailure),
}

fn stage_label() -> String {
    ruffle_render::profile::next_frame()
        .map(|n| format!("Stage {n}"))
        .unwrap_or_else(|| "Frame commands".into())
}

impl PendingStage {
    pub(super) fn cancelled(&self) -> bool {
        self.draw.strong_count() == 0
    }
}

impl<T: RenderTarget> WgpuRenderBackend<T> {
    pub(super) fn stage_draw_route(
        &self,
        commands: &CommandList,
        format: wgpu::TextureFormat,
    ) -> StageDrawRoute {
        let device = self.descriptors.runtime.generation();
        if matches!(
            format,
            wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Bgra8Unorm
        ) && crate::graph_encoder::SurfaceCommands::pixel_aligned_caches(commands, device)
        {
            StageDrawRoute::AlignedBitmaps
        } else if PreparedSnapshot::direct_resident_draws(commands, device) {
            StageDrawRoute::Resident
        } else {
            StageDrawRoute::Graph
        }
    }

    pub(super) fn next_stage_generation(&self) -> Result<u64, RenderFailure> {
        self.packet_key
            .target_generation
            .checked_add(1)
            .ok_or_else(|| {
                RenderFailure::new(
                    RenderFailureKind::Internal,
                    "stage target generation exhausted",
                )
            })
    }

    pub(super) fn invalidate_stage_packets(&mut self, generation: u64) {
        self.pending_stage = None;
        self.last_stage_attachment = None;
        self.packet_key.target_generation = generation;
    }

    /// Consume the reliable cache writes while their VM inputs are live. The
    /// resulting picture can replace an unstarted picture on this endpoint.
    pub fn capture_stage_packet(
        &mut self,
        clear: Color,
        commands: CommandList,
        cache_entries: Vec<BitmapCacheEntry>,
    ) -> Result<FramePacket, RenderFailure> {
        self.capture_stage(clear, commands, cache_entries, false)?
            .ok_or_else(|| {
                RenderFailure::new(
                    RenderFailureKind::BudgetExceeded,
                    "owned GPU payload queue is full",
                )
            })
    }

    /// Realtime callers can retry after transient pressure. If the snapshot would
    /// never fit, encode it now and keep only the native image until dispatch.
    pub fn try_capture_stage_packet(
        &mut self,
        clear: Color,
        commands: CommandList,
        cache_entries: Vec<BitmapCacheEntry>,
    ) -> Result<Option<FramePacket>, RenderFailure> {
        // Reliable cache passes share the ordered stream with the final picture.
        // A synchronous dependency can flush a recorded prefix before dispatch.
        self.active_frame.command_encoder.raw.defer_passes();
        self.capture_stage(clear, commands, cache_entries, true)
    }

    fn capture_stage(
        &mut self,
        clear: Color,
        commands: CommandList,
        cache_entries: Vec<BitmapCacheEntry>,
        allow_oversized_draw: bool,
    ) -> Result<Option<FramePacket>, RenderFailure> {
        use ruffle_render::profile::{NativePhase, native_time};

        self.descriptors.runtime.check_health()?;
        self.pending_stage = None;
        // The VM has already marked these cache entries current. Their writes
        // stay on the ordered encoder even if the final picture has to wait.
        self.encode_stage_caches(cache_entries, true)?;
        let route = self.stage_draw_route(&commands, self.target.format());
        let prepared = {
            let _timer = native_time(NativePhase::StageSnapshotCapture);
            PreparedSnapshot::capture_for_device(&commands, Some(self.packet_key.device))?
        };
        let bytes = prepared.packet_bytes();
        let oversized =
            allow_oversized_draw && bytes > self.descriptors.runtime.config().staging_limit;
        let charge = if oversized { 0 } else { bytes };
        let reservation = self
            .descriptors
            .runtime
            .reserve_payload(crate::gpu_runtime::PayloadKind::Frame, charge);
        let payload = match reservation {
            Ok(ticket) => ticket,
            Err(error) if error.kind() == RenderFailureKind::BudgetExceeded => return Ok(None),
            Err(error) => return Err(error),
        };
        let draw = PacketDraw {
            clear,
            snapshot: prepared.snapshot,
            route,
        };
        let bindings = prepared.bindings;
        // Context3D submits through an independent encoder. Order the old
        // pixels on the shared queue before that encoder can reuse its target.
        let stage3d = bindings.reads_stage3d;
        let packet = if oversized || stage3d {
            let saved = self.encode_saved_stage(draw, bindings, stage3d)?;
            self.stage_packet(None, StageContent::Encoded(saved), Some(payload))?
        } else {
            self.stage_packet(Some(draw), StageContent::Live(bindings), Some(payload))?
        };
        Ok(Some(packet))
    }

    fn stage_packet(
        &mut self,
        draw: Option<PacketDraw>,
        content: StageContent,
        payload: Option<crate::gpu_runtime::OwnedPayload>,
    ) -> Result<FramePacket, RenderFailure> {
        self.packet_key.packet = self.packet_key.packet.checked_add(1).ok_or_else(|| {
            RenderFailure::new(
                RenderFailureKind::Internal,
                "stage packet sequence exhausted",
            )
        })?;
        self.packet_key.reservation = self.target.frame_reservation();
        self.packet_key.operation = self.active_frame.operations.applied();
        let draw = Arc::new(draw);
        self.pending_stage = Some(PendingStage {
            key: self.packet_key,
            draw: Arc::downgrade(&draw),
            content,
        });
        Ok(FramePacket {
            payload,
            key: self.packet_key,
            draw,
        })
    }

    /// Submit a captured picture into the currently reserved stage output.
    /// Rejection of an obsolete packet leaves the successor's reservation live.
    pub fn submit_stage_packet(
        &mut self,
        packet: FramePacket,
    ) -> Result<ruffle_render::backend::FrameSubmission, RenderFailure> {
        let frame = self.packet_output(&packet)?;
        self.submit_packet_to(frame, packet)
    }

    /// Resolve owner-local bindings here, then hand the executor the recorded
    /// native commands with their queue position. The target frame stays local.
    pub fn encode_stage_packet(
        &mut self,
        packet: FramePacket,
    ) -> Result<(crate::gpu_resources::StageWork, T::Frame), RenderFailure> {
        let frame = self.packet_output(&packet)?;
        self.active_frame.command_encoder.record().defer_passes();
        self.draw_packet(&frame, packet)?;
        Ok((self.take_stage_encoder()?.into_stage_work()?, frame))
    }

    fn packet_output(&mut self, packet: &FramePacket) -> Result<T::Frame, RenderFailure> {
        self.descriptors.runtime.check_health()?;
        if self.pending_stage.as_ref().map(|p| p.key) != Some(packet.key)
            || self.target.frame_reservation() != packet.key.reservation
        {
            return Err(RenderFailure::new(
                RenderFailureKind::Validation,
                "obsolete stage packet",
            ));
        }
        self.take_stage_output()
    }

    fn submit_packet_to(
        &mut self,
        frame: T::Frame,
        packet: FramePacket,
    ) -> Result<ruffle_render::backend::FrameSubmission, RenderFailure> {
        self.draw_packet(&frame, packet)?;
        self.finish_stage(frame)
    }

    fn draw_packet(&mut self, frame: &T::Frame, packet: FramePacket) -> Result<(), RenderFailure> {
        let mut payload = packet.payload;
        if let Some(ticket) = &mut payload {
            ticket.begin_encoding();
        }
        let pending = self.pending_stage.take().expect("matched pending stage");
        match pending.content {
            StageContent::Failed(error) => return Err(error),
            StageContent::Live(bindings) => {
                let draw = Arc::unwrap_or_clone(packet.draw).expect("live stage commands");
                let clear = draw.clear;
                let commands = self.plan_stage_packet(draw, bindings)?;
                self.encode_stage_draw(frame.view(), clear, commands, stage_label())?;
            }
            StageContent::Encoded(saved) => {
                let _pass = self
                    .descriptors
                    .device
                    .pass_context(crate::gpu_resources::diagnostics::Context::Stage);
                run_copy_pipeline(
                    &self.descriptors,
                    self.target.format(),
                    frame.view(),
                    &saved.1,
                    1,
                    &mut self
                        .profiler
                        .scope(stage_label(), self.active_frame.encoder()),
                )?;
            }
        }
        Ok(())
    }

    fn plan_stage_packet(
        &mut self,
        draw: PacketDraw,
        bindings: SnapshotBindings,
    ) -> Result<crate::graph_encoder::SurfaceCommands, RenderFailure> {
        use crate::graph_encoder::SurfaceCommands;
        let _prepare = ruffle_render::profile::native_time(
            ruffle_render::profile::NativePhase::CommandPreparation,
        );
        let mut prepared = PreparedSnapshot {
            snapshot: draw.snapshot,
            bindings,
        };
        match draw.route {
            StageDrawRoute::AlignedBitmaps | StageDrawRoute::Resident => {
                prepared.validate(self)?;
                let commands = prepared.direct_commands()?;
                Ok(match draw.route {
                    StageDrawRoute::AlignedBitmaps => SurfaceCommands::CachedBitmaps(commands),
                    _ => SurfaceCommands::ResidentDraws(commands),
                })
            }
            StageDrawRoute::Graph => {
                if let Some(scale) = self.stage_projection() {
                    prepared
                        .snapshot
                        .project_stage(scale, self.descriptors.backend);
                }
                let graph = crate::graph_encoder::GraphEncoder::from_prepared(
                    self,
                    prepared,
                    ruffle_render::region::RenderRect {
                        x: 0,
                        y: 0,
                        width: self.target.width(),
                        height: self.target.height(),
                    },
                    self.surface.sample_count(),
                    crate::pass_graph::Load::Clear(draw.clear),
                )?;
                Ok(SurfaceCommands::Graph(graph))
            }
        }
    }

    pub(super) fn preserve_stage_before_write(
        &mut self,
        destination: &BitmapHandle,
    ) -> Result<(), RenderFailure> {
        let Some(pending) = &self.pending_stage else {
            return Ok(());
        };
        let Some(draw) = pending.draw.upgrade() else {
            self.pending_stage = None;
            return Ok(());
        };
        let StageContent::Live(bindings) = &pending.content else {
            return Ok(());
        };
        if !bindings.reads(crate::render_snapshot::bitmap_version(destination)?) {
            return Ok(());
        }

        let mut pending = self.pending_stage.take().expect("live stage");
        let StageContent::Live(bindings) = pending.content else {
            unreachable!()
        };
        let draw = Arc::unwrap_or_clone(draw).expect("live stage commands");
        let result = self.encode_saved_stage(draw, bindings, false);
        let status = result.as_ref().map(|_| ()).map_err(Clone::clone);
        pending.content = match result {
            Ok(saved) => StageContent::Encoded(saved),
            Err(error) => StageContent::Failed(error),
        };
        self.pending_stage = Some(pending);
        status
    }

    fn encode_saved_stage(
        &mut self,
        draw: PacketDraw,
        bindings: SnapshotBindings,
        submit_before_return: bool,
    ) -> Result<SavedStage, RenderFailure> {
        // Encode V before a write to V+1, including bitmap fills already
        // baked into resident shape bind groups, without a CPU readback.
        let clear = draw.clear;
        let commands = self.plan_stage_packet(draw, bindings)?;
        let saved = self.offscreen_texture_pool.get_texture(
            &self.descriptors,
            wgpu::Extent3d {
                width: self.target.width(),
                height: self.target.height(),
                depth_or_array_layers: 1,
            },
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
            self.target.format(),
            1,
        )?;
        self.encode_stage_draw(&saved.1, clear, commands, "Preserve stage pixels".into())?;
        if submit_before_return {
            self.active_frame.submit_direct(&self.descriptors)?;
            ruffle_render::profile::work(|w| w.submit_stage_preserve += 1);
        }
        Ok(saved)
    }

    fn take_stage_output(&mut self) -> Result<T::Frame, RenderFailure> {
        self.stage_frame.take().ok_or_else(|| {
            RenderFailure::new(
                RenderFailureKind::Internal,
                "stage submission without a reserved output",
            )
        })
    }

    fn encode_stage_caches(
        &mut self,
        cache_entries: Vec<BitmapCacheEntry>,
        packet: bool,
    ) -> Result<(), RenderFailure> {
        let _timer = ruffle_render::profile::native_time(
            ruffle_render::profile::NativePhase::StageCacheEncode,
        );
        ruffle_render::profile::work(|w| w.cache_encode_entries += cache_entries.len() as u64);
        self.descriptors.runtime.check_health()?;
        let repeated_tiles = self
            .filtered_tiles
            .as_mut()
            .is_some_and(|tiles| tiles.begin_frame());
        self.surface.repeated_tiles =
            packet && self.descriptors.backend == wgpu::Backend::Vulkan && repeated_tiles;
        if let Some(bitmaps) = &self.retained_bitmaps {
            let budget = self.descriptors.runtime.config();
            let size = self.surface.size();
            let samples = self.surface.sample_count();
            let attachment =
                u64::from(size.width) * u64::from(size.height) * 4 * u64::from(samples);
            // A large MSAA stage and its child layers can overlap another
            // submission. Reserve room by aging only unused display leases.
            let trim = samples > 1
                && attachment > budget.transient_watermark
                && self
                    .descriptors
                    .runtime
                    .scheduler()
                    .bytes(crate::resource_scheduler::ReclaimClass::Cache)
                    > budget.cache_limit / 2;
            bitmaps.begin_frame(self.surface.repeated_tiles, trim);
        }
        if let Some(inputs) = self.descriptors.blend_inputs.get() {
            inputs.begin_frame();
        }
        self.surface.display = self
            .display_enhancer
            .as_ref()
            .filter(|e| e.enabled())
            .cloned();
        self.encode_bitmap_caches(cache_entries, None)
    }

    pub(super) fn encode_bitmap_caches(
        &mut self,
        cache_entries: Vec<BitmapCacheEntry>,
        offscreen_quality: Option<StageQuality>,
    ) -> Result<(), RenderFailure> {
        let _pass = self
            .descriptors
            .device
            .pass_context(crate::gpu_resources::diagnostics::Context::Offscreen);
        let quality = offscreen_quality.unwrap_or(self.surface.quality());
        let stage_display = self
            .surface
            .display
            .as_ref()
            .filter(|_| offscreen_quality.is_none())
            .cloned();
        let profile_tile_targets =
            self.filtered_tiles.is_some() && ruffle_render::profile::enabled();
        // Keep all timer queries with their resolve commands. A cache entry
        // is a complete sequence of passes, including any nested debug groups.
        let split = self.descriptors.parallel_stage_encoding
            && !self.profiler.settings().enable_timer_queries;
        let count = cache_entries.len();
        // BitmapData.draw records live passes before the next stage packet.
        // Only split large groups on an established packet route. The midpoint
        // leaves a second group to record while the first encoder finishes.
        let offscreen_midpoint =
            (split && offscreen_quality.is_some() && self.packet_key.packet != 0 && count >= 64)
                .then_some(count / 2);
        for (index, entry) in cache_entries.into_iter().enumerate() {
            let encoder = &mut self.active_frame.command_encoder.raw;
            if split && offscreen_quality.is_none() {
                encoder.stage_cache_boundary(index, count)?;
            } else if offscreen_midpoint == Some(index) {
                encoder.offscreen_cache_boundary()?;
            }
            let prepared = crate::render_snapshot::PreparedSnapshot::capture(&entry.commands)?;
            // Filter tiles, group reuse and strip rendering are unsafe only
            // for passes that can sample a derived texture. Capture includes
            // nested blends, shared commands and both sides of alpha masks.
            let display = stage_display
                .as_ref()
                .filter(|_| prepared.bindings.samples_display_target);
            // Only stage caches participate in redraw history and filtered tile reuse.
            let image =
                (&*entry.handle.0 as &dyn Any).downcast_ref::<crate::bitmap_cache::CacheImage>();
            let cache = image.filter(|_| offscreen_quality.is_none());
            let first_output = if self.descriptors.draw_filter_output
                && offscreen_quality.is_some()
                && !entry.filters.is_empty()
                // Direct filters can reuse the original attachment during the chain.
                && self.descriptors.filter_cache_writeback
                    != crate::descriptors::FilterCacheWriteback::FilterOutput
                && let Some(image) = image
            {
                // A previously captured stage may still need the initial pixels.
                self.preserve_stage_before_write(&entry.handle)?;
                image
                    .unwritten_size(self.descriptors.runtime.generation())
                    .map(|size| (image, size))
            } else {
                None
            };
            let target_was_unmaterialized = display.is_none()
                && profile_tile_targets
                && cache.is_some_and(|cache| {
                    !cache.is_resident_on(self.descriptors.runtime.generation())
                });
            let (texture, (width, height), format) = if let Some((_, size)) = first_output {
                (None, size, wgpu::TextureFormat::Rgba8Unorm)
            } else {
                let target = as_texture(&entry.handle, &self.descriptors.device)?;
                (
                    Some(target),
                    (target.texture.width(), target.texture.height()),
                    target.texture.format(),
                )
            };
            let valid = ruffle_render::region::RenderRect {
                x: 0,
                y: 0,
                width,
                height,
            };
            let (dirty, history) = if let Some(cache) = cache {
                cache.prepare_redraw(
                    &prepared.snapshot,
                    entry.clear,
                    quality,
                    &entry.filters,
                    self.descriptors.runtime.scheduler(),
                )
            } else {
                (ruffle_render::region::RenderRegion::Full, None)
            };
            let Some(dirty) = dirty.clip(valid) else {
                if let Some(cache) = cache {
                    cache.finish_redraw(history);
                }
                if offscreen_quality.is_none() {
                    ruffle_render::profile::work(|w| w.cache_unchanged_skips += 1);
                }
                continue;
            };
            if texture.is_some() {
                self.preserve_read_before_write(&entry.handle)?;
            }
            let tile = if display.is_none() && self.filtered_tiles.is_some() && cache.is_some() {
                crate::filtered_tiles::Input::capture(
                    &prepared,
                    &entry.filters,
                    entry.clear,
                    quality,
                    self.surface.sample_count(),
                    valid.width,
                    valid.height,
                )
            } else {
                None
            };
            if let (Some(tiles), Some(input), Some(texture)) =
                (&mut self.filtered_tiles, &tile, texture)
            {
                if let Some(id) = tiles.replay(
                    input,
                    &texture.texture,
                    self.active_frame.command_encoder.record(),
                ) {
                    self.finish_bitmap_write(&entry.handle)?;
                    ruffle_render::profile::work(|w| {
                        w.filtered_tile_hits += 1;
                        if target_was_unmaterialized {
                            w.filtered_tile_hits_on_unmaterialized_targets += 1;
                            w.filtered_tile_unmaterialized_target_pixels +=
                                u64::from(valid.width) * u64::from(valid.height);
                        }
                    });
                    if let Some(cache) = cache {
                        cache
                            .filtered_id
                            .store(id, std::sync::atomic::Ordering::Relaxed);
                        cache.finish_redraw(history);
                    }
                    self.active_frame.maybe_flush(&self.descriptors)?;
                    continue;
                }
                ruffle_render::profile::work(|w| w.filtered_tile_misses += 1);
            }
            let samples = self.surface.sample_count();
            // Even a quiet frame can reuse output from a busier frame.
            let group_key = if display.is_none()
                && tile.is_none()
                && self.filter_groups.is_some()
                && !entry.filters.is_empty()
                && history.is_some()
                && prepared.versioned_filter_inputs()
            {
                history
                    .as_ref()
                    .and_then(|h| h.group_key(width, height, samples))
            } else {
                None
            };
            if let (Some(key), Some(groups), Some(cache), Some(target), Some(next)) = (
                group_key,
                &self.filter_groups,
                cache,
                texture,
                history.as_ref(),
            ) && let Some((source, pixels)) = groups.lookup(
                key,
                next,
                cache,
                samples,
                &self.active_frame.command_encoder.raw,
            ) {
                self.active_frame
                    .command_encoder
                    .record()
                    .copy_texture_to_texture(
                        source.as_image_copy(),
                        target.texture.as_image_copy(),
                        wgpu::Extent3d {
                            width,
                            height,
                            depth_or_array_layers: 1,
                        },
                    );
                self.finish_bitmap_write(&entry.handle)?;
                cache
                    .filtered_id
                    .store(pixels, std::sync::atomic::Ordering::Relaxed);
                cache.finish_redraw(history);
                ruffle_render::profile::work(|w| w.cache_filter_replays += 1);
                self.active_frame.maybe_flush(&self.descriptors)?;
                continue;
            }
            let (input, output) = crate::bitmap_cache::filter_regions(dirty, valid, &entry.filters);
            let partial = input != valid;
            let surface = Surface::new(
                &self.descriptors,
                quality,
                input.width,
                input.height,
                format,
            )?
            .with_origin([input.x, input.y])
            .with_stage_options(
                display.cloned(),
                offscreen_quality.is_none() && self.surface.repeated_tiles,
            );
            let strip_rows = if cache.is_some()
                && !partial
                && display.is_none()
                && format == wgpu::TextureFormat::Rgba8Unorm
                && texture
                    .is_some_and(|t| t.texture.usage().contains(wgpu::TextureUsages::COPY_DST))
            {
                strips::rows(
                    &prepared,
                    &entry.handle,
                    input,
                    surface.sample_count(),
                    self.descriptors.runtime.config(),
                )?
            } else {
                None
            };
            let mut graph = crate::graph_encoder::GraphEncoder::from_prepared(
                self,
                prepared,
                input,
                surface.sample_count(),
                crate::pass_graph::Load::Clear(entry.clear),
            )?;
            // Nested blends and alpha masks overlap two or more MSAA color targets.
            // A direct raster only needs one. Keep its original projection, including
            // the hardware interpolation used by fractionally scaled bitmaps.
            let strip_rows = strip_rows.filter(|_| !graph.graph.direct_attachment());
            let filter_passes = if entry.filters.is_empty() {
                None
            } else {
                let max_groups = if self.descriptors.compute_filters {
                    self.descriptors.capabilities.max_compute_groups
                } else {
                    0
                };
                Some(
                    graph
                        .graph
                        .take_filter_chain(&entry.filters, input, format, max_groups)?,
                )
            };
            ruffle_render::profile::work(|w| {
                w.offscreen_targets += 1;
                w.offscreen_pixels += u64::from(input.width) * u64::from(input.height);
            });
            let color = wgpu::Color {
                r: f64::from(entry.clear.r) / 255.0,
                g: f64::from(entry.clear.g) / 255.0,
                b: f64::from(entry.clear.b) / 255.0,
                a: f64::from(entry.clear.a) / 255.0,
            };
            let destination = if !partial
                && self.descriptors.filter_cache_writeback
                    == crate::descriptors::FilterCacheWriteback::FilterOutput
                && let Some(texture) = texture
                && texture.texture.format() == wgpu::TextureFormat::Rgba8Unorm
                && texture.texture.sample_count() == 1
                && texture
                    .texture
                    .usage()
                    .contains(wgpu::TextureUsages::RENDER_ATTACHMENT)
            {
                Some(FilterSource::for_entire_texture(
                    &texture.texture,
                    texture.view()?,
                ))
            } else {
                None
            };
            // A standalone glow or shadow still samples the unfiltered image in its final pass.
            let separate_source = destination.is_some()
                && matches!(
                    entry.filters.as_slice(),
                    [Filter::GlowFilter(_) | Filter::DropShadowFilter(_)]
                );
            let mode = if !partial
                && !separate_source
                && let Some(texture) = texture
            {
                RenderTargetMode::ExistingWithView(texture.view()?.clone(), color)
            } else {
                RenderTargetMode::FreshWithColor(color)
            };
            let (mut target, mut scope) = if let Some(rows) = strip_rows {
                let target =
                    self.draw_cache_strips(&surface, graph, input, rows, mode, entry.clear)?;
                let scope = self
                    .profiler
                    .scope("Finish CAB", self.active_frame.command_encoder.record());
                (target, scope)
            } else {
                let commands = graph.into_commands()?;
                let mut scope = self
                    .profiler
                    .scope("Draw to CAB", self.active_frame.command_encoder.record());
                let target = surface.draw_commands(
                    mode,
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
                (target, scope)
            };
            let mut filtered = false;
            if let Some(plan) = filter_passes
                && let Some(result) = self.descriptors.filters.apply_chain(
                    &self.descriptors,
                    &mut scope.scope("Filter chain"),
                    &mut self.offscreen_texture_pool,
                    &mut self.active_frame.staging_belt,
                    FilterSource::for_entire_texture(target.color_texture(), target.color_view()),
                    &entry.filters,
                    plan,
                    destination,
                )?
            {
                target = result;
                filtered = true;
            }
            let texture = if let Some(texture) = texture {
                texture
            } else {
                let (image, _) = first_output.expect("unmaterialized draw-local cache");
                let Some(result) = image.adopt_filter_output(target) else {
                    drop(scope);
                    self.finish_bitmap_write(&entry.handle)?;
                    self.active_frame.maybe_flush(&self.descriptors)?;
                    continue;
                };
                // Even a no-op filter drew its source into a temporary target.
                target = result;
                filtered = true;
                as_texture(&entry.handle, &self.descriptors.device)?
            };
            if partial {
                scope.copy_texture_to_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: target.color_texture(),
                        mip_level: 0,
                        origin: wgpu::Origin3d {
                            x: output.x - input.x,
                            y: output.y - input.y,
                            z: 0,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyTextureInfo {
                        texture: &texture.texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d {
                            x: output.x,
                            y: output.y,
                            z: 0,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::Extent3d {
                        width: output.width,
                        height: output.height,
                        depth_or_array_layers: 1,
                    },
                );
            } else if filtered && target.color_texture() == &texture.texture {
                ruffle_render::profile::work(|w| w.filter_cache_direct_outputs += 1);
            } else if filtered {
                let source = target.color_texture();
                let destination = &texture.texture;
                let mut copy = scope.scope("Copy filtered to CAB");
                if self.descriptors.filter_cache_writeback
                    == crate::descriptors::FilterCacheWriteback::Transfer
                    && source.format() == wgpu::TextureFormat::Rgba8Unorm
                    && source.format() == destination.format()
                    && source.size() == destination.size()
                    && source.sample_count() == 1
                    && destination.sample_count() == 1
                    && source.usage().contains(wgpu::TextureUsages::COPY_SRC)
                    && destination.usage().contains(wgpu::TextureUsages::COPY_DST)
                {
                    // Drawing into an existing cache can overwrite its entire source
                    // image. Restore the full filtered result even when its halo
                    // expanded a smaller dirty region to cover the whole input.
                    copy.copy_texture_to_texture(
                        source.as_image_copy(),
                        destination.as_image_copy(),
                        source.size(),
                    );
                    ruffle_render::profile::work(|w| {
                        w.filter_cache_transfers += 1;
                        w.copy_bytes += u64::from(valid.width) * u64::from(valid.height) * 4;
                    });
                } else {
                    ruffle_render::profile::work(|w| w.filter_cache_draw_copies += 1);
                    run_copy_pipeline(
                        &self.descriptors,
                        destination.format(),
                        texture.view()?,
                        target.color_view(),
                        source.sample_count(),
                        &mut copy,
                    )?;
                }
            }
            drop(scope);
            self.finish_bitmap_write(&entry.handle)?;
            if offscreen_quality.is_none() {
                ruffle_render::profile::work(|w| {
                    if partial {
                        w.cache_partial_redraws += 1;
                    } else {
                        w.cache_full_redraws += 1;
                    }
                });
            }
            if let (Some(tiles), Some(input), Some(cache)) = (&mut self.filtered_tiles, tile, cache)
                && let Some(id) = tiles.store(
                    input,
                    &texture.texture,
                    &self.descriptors.device,
                    self.active_frame.command_encoder.record(),
                )?
            {
                cache
                    .filtered_id
                    .store(id, std::sync::atomic::Ordering::Relaxed);
            }
            if let Some(cache) = cache {
                cache.finish_redraw(history);
                if !partial && let (Some(key), Some(groups)) = (group_key, &self.filter_groups) {
                    groups.store(
                        key,
                        cache,
                        samples,
                        self.active_frame.command_encoder.raw.pending_bitmap_write(),
                        count,
                    );
                }
            }
            self.active_frame.maybe_flush(&self.descriptors)?;
        }

        Ok(())
    }

    fn stage_projection(&self) -> Option<ruffle_render::matrix::Matrix> {
        let size = self.surface.size();
        ((size.width, size.height) != (self.viewport.width, self.viewport.height)).then(|| {
            ruffle_render::matrix::Matrix::scale(
                size.width as f32 / self.viewport.width as f32,
                size.height as f32 / self.viewport.height as f32,
            )
        })
    }

    fn encode_stage_draw(
        &mut self,
        view: &crate::gpu_resources::TextureView,
        clear: Color,
        graph: crate::graph_encoder::SurfaceCommands,
        label: String,
    ) -> Result<(), RenderFailure> {
        use crate::graph_encoder::SurfaceCommands;
        let graph = match graph {
            SurfaceCommands::ResidentDraws(list) | SurfaceCommands::CachedBitmaps(list)
                if self.stage_projection().is_some() =>
            {
                SurfaceCommands::ViewportDraws(list, self.viewport)
            }
            other => other,
        };
        let _pass = self
            .descriptors
            .device
            .pass_context(crate::gpu_resources::diagnostics::Context::Stage);
        let attachment = self.surface.draw_graph_and_copy_to(
            view,
            RenderTargetMode::FreshWithColor(wgpu::Color {
                r: f64::from(clear.r) / 255.0,
                g: f64::from(clear.g) / 255.0,
                b: f64::from(clear.b) / 255.0,
                a: f64::from(clear.a) / 255.0,
            }),
            &self.descriptors,
            &mut self.active_frame.staging_belt,
            &mut self.chunk_buffers,
            &mut self
                .profiler
                .scope(label, self.active_frame.command_encoder.record()),
            &self.meshes,
            graph,
            LayerRef::None,
            &mut self.texture_pool,
        )?;
        self.last_stage_attachment = Some(attachment);
        Ok(())
    }

    fn finish_stage(
        &mut self,
        frame_output: T::Frame,
    ) -> Result<ruffle_render::backend::FrameSubmission, RenderFailure> {
        let encoder = self.take_stage_encoder()?;
        let index = {
            let _submit = ruffle_render::profile::time(ruffle_render::profile::Phase::RenderSubmit);
            self.target.submit_encoder(
                &self.descriptors.device,
                &self.descriptors.queue,
                self.descriptors.runtime.health(),
                encoder,
                frame_output,
            )?
        };
        self.confirm_stage_submission(index)?;
        Ok(ruffle_render::backend::FrameSubmission::Submitted)
    }

    fn take_stage_encoder(
        &mut self,
    ) -> Result<crate::gpu_resources::CommandEncoder, RenderFailure> {
        if let Some(e) = &self.surface.display {
            e.finish_frame(self.active_frame.command_encoder.record())?;
        }
        self.profiler
            .resolve_queries(self.active_frame.command_encoder.record());
        self.profiler
            .end_frame(&self.active_frame.command_encoder.raw)
            .map_err(|error| self.descriptors.runtime.health().record(error.into()))?;
        let sample_time = self.decay_idle_pool.then(std::time::Instant::now);
        let (idle, peak, combined) = self.budget.end_frame(sample_time);
        ruffle_render::profile::pool(idle, peak, combined);
        self.texture_pool.end_frame();
        self.offscreen_texture_pool.end_frame();
        self.descriptors.materials.prune_expired_views();
        self.active_frame.take_encoder(&self.descriptors)
    }

    pub fn confirm_stage_submission(
        &mut self,
        index: wgpu::SubmissionIndex,
    ) -> Result<(), RenderFailure> {
        self.last_submission = Some(index);
        self.active_frame.staging_belt.recall();
        ruffle_render::profile::submitted();
        ruffle_render::profile::work(|w| w.submit_stage += 1);
        self.collect_gpu_samples();

        self.descriptors.runtime.check_health()
    }

    pub(super) fn submit_inline_frame(
        &mut self,
        clear: Color,
        commands: CommandList,
        cache_entries: Vec<BitmapCacheEntry>,
    ) -> Result<ruffle_render::backend::FrameSubmission, crate::gpu_runtime::RenderFailure> {
        let _render_backend =
            ruffle_render::profile::time(ruffle_render::profile::Phase::RenderBackend);
        let frame_output = self.take_stage_output()?;
        self.pending_stage = None;
        self.encode_stage_caches(cache_entries, false)?;
        let graph = if self.owned_frames || self.stage_projection().is_some() {
            // An immediately consumed, resident-only list may borrow its VM
            // pages until this call returns. Queued packets always own theirs.
            let route = self.stage_draw_route(&commands, self.target.format());
            match route {
                StageDrawRoute::Resident => {
                    crate::graph_encoder::SurfaceCommands::ResidentDraws(commands)
                }
                StageDrawRoute::AlignedBitmaps => {
                    crate::graph_encoder::SurfaceCommands::CachedBitmaps(commands)
                }
                StageDrawRoute::Graph => {
                    let prepared = PreparedSnapshot::capture_for_device(
                        &commands,
                        Some(self.packet_key.device),
                    )?;
                    self.plan_stage_packet(
                        PacketDraw {
                            clear,
                            route,
                            snapshot: prepared.snapshot,
                        },
                        prepared.bindings,
                    )?
                }
            }
        } else {
            self.prepare_commands(
                commands,
                self.target.width(),
                self.target.height(),
                self.surface.quality(),
                self.target.format(),
                crate::pass_graph::Load::Clear(clear),
            )?
        };
        self.encode_stage_draw(frame_output.view(), clear, graph, stage_label())?;
        self.finish_stage(frame_output)
    }
}

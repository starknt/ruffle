//! Stage passes carry native object handles and value arguments. The producer
//! resolves VM bindings and leases. The consumer opens the actual wgpu passes,
//! records draws and transfers in order, then finishes the same encoder.
use std::{num::NonZeroU32, ops::Range};
use wgpu::{Buffer, BufferSlice, Extent3d, QuerySet, TextureView};

type Replay = Box<dyn FnOnce(&mut wgpu::CommandEncoder) + Send>;
enum Command {
    Raster(Box<RasterBatch>),
    Compute(ComputeBatch),
    Transfer(Replay),
}

pub(super) struct NativeEncoder {
    pub(super) immediate: wgpu::CommandEncoder,
    commands: Option<Vec<Command>>,
}
impl NativeEncoder {
    pub(super) fn new(immediate: wgpu::CommandEncoder) -> Self {
        Self {
            immediate,
            commands: None,
        }
    }
    pub(super) fn defer(&mut self) {
        self.commands.get_or_insert_with(Vec::new);
    }
    pub(super) fn deferred(&self) -> bool {
        self.commands.is_some()
    }
    #[cfg(test)]
    pub(super) fn raster_count(&self) -> usize {
        self.commands
            .iter()
            .flatten()
            .filter(|cmd| matches!(cmd, Command::Raster(_)))
            .count()
    }
    pub(super) fn replay(&mut self) {
        if let Some(commands) = self.commands.take() {
            let _span = ruffle_render::profile::native_time(
                ruffle_render::profile::NativePhase::StagePassEncode,
            );
            for cmd in commands {
                match cmd {
                    Command::Raster(batch) => batch.encode(&mut self.immediate),
                    Command::Compute(batch) => batch.encode(&mut self.immediate),
                    Command::Transfer(apply) => apply(&mut self.immediate),
                }
            }
        }
    }
    pub(super) fn begin_render_pass(
        &mut self,
        desc: &wgpu::RenderPassDescriptor<'_>,
    ) -> Raster<'_> {
        let Some(list) = &mut self.commands else {
            return Raster::Live(self.immediate.begin_render_pass(desc));
        };
        list.push(Command::Raster(Box::new(RasterBatch::new(desc))));
        let Some(Command::Raster(batch)) = list.last_mut() else {
            unreachable!()
        };
        Raster::Deferred(&mut batch.draws)
    }
    pub(super) fn begin_compute_pass(
        &mut self,
        desc: &wgpu::ComputePassDescriptor<'_>,
    ) -> Compute<'_> {
        let Some(list) = &mut self.commands else {
            return Compute::Live(self.immediate.begin_compute_pass(desc));
        };
        list.push(Command::Compute(ComputeBatch {
            label: desc.label.map(str::to_owned),
            timestamps: desc.timestamp_writes.as_ref().map(|t| {
                (
                    t.query_set.clone(),
                    t.beginning_of_pass_write_index,
                    t.end_of_pass_write_index,
                )
            }),
            dispatch: Vec::new(),
        }));
        let Some(Command::Compute(batch)) = list.last_mut() else {
            unreachable!()
        };
        Compute::Deferred(&mut batch.dispatch)
    }
}

type Timestamps = (QuerySet, Option<u32>, Option<u32>);
struct ColorTarget {
    view: TextureView,
    resolve: Option<TextureView>,
    slice: Option<u32>,
    ops: wgpu::Operations<wgpu::Color>,
}
struct DepthTarget {
    view: TextureView,
    depth: Option<wgpu::Operations<f32>>,
    stencil: Option<wgpu::Operations<u32>>,
}
struct RasterBatch {
    label: Option<String>,
    colors: smallvec::SmallVec<[Option<ColorTarget>; 2]>,
    depth: Option<DepthTarget>,
    timestamps: Option<Timestamps>,
    occlusion: Option<QuerySet>,
    multiview: Option<NonZeroU32>,
    draws: Vec<Draw>,
}
impl RasterBatch {
    fn new(desc: &wgpu::RenderPassDescriptor<'_>) -> Self {
        Self {
            label: desc.label.map(str::to_owned),
            colors: desc
                .color_attachments
                .iter()
                .map(|opt| {
                    opt.as_ref().map(|a| ColorTarget {
                        view: a.view.clone(),
                        resolve: a.resolve_target.cloned(),
                        slice: a.depth_slice,
                        ops: a.ops,
                    })
                })
                .collect(),
            depth: desc.depth_stencil_attachment.as_ref().map(|a| DepthTarget {
                view: a.view.clone(),
                depth: a.depth_ops,
                stencil: a.stencil_ops,
            }),
            timestamps: desc.timestamp_writes.as_ref().map(|t| {
                (
                    t.query_set.clone(),
                    t.beginning_of_pass_write_index,
                    t.end_of_pass_write_index,
                )
            }),
            occlusion: desc.occlusion_query_set.cloned(),
            multiview: desc.multiview_mask,
            draws: Vec::new(),
        }
    }
    fn encode(self, encoder: &mut wgpu::CommandEncoder) {
        let colors: smallvec::SmallVec<[_; 2]> = self
            .colors
            .iter()
            .map(|a| {
                a.as_ref().map(|a| wgpu::RenderPassColorAttachment {
                    view: &a.view,
                    depth_slice: a.slice,
                    resolve_target: a.resolve.as_ref(),
                    ops: a.ops,
                })
            })
            .collect();
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: self.label.as_deref(),
            color_attachments: &colors,
            depth_stencil_attachment: self.depth.as_ref().map(|a| {
                wgpu::RenderPassDepthStencilAttachment {
                    view: &a.view,
                    depth_ops: a.depth,
                    stencil_ops: a.stencil,
                }
            }),
            timestamp_writes: self.timestamps.as_ref().map(|(set, start, end)| {
                wgpu::RenderPassTimestampWrites {
                    query_set: set,
                    beginning_of_pass_write_index: *start,
                    end_of_pass_write_index: *end,
                }
            }),
            occlusion_query_set: self.occlusion.as_ref(),
            multiview_mask: self.multiview,
        });
        for cmd in self.draws {
            cmd.encode(&mut pass);
        }
    }
}

pub(super) enum Raster<'a> {
    Live(wgpu::RenderPass<'a>),
    Deferred(&'a mut Vec<Draw>),
}
pub(super) enum Compute<'a> {
    Live(wgpu::ComputePass<'a>),
    Deferred(&'a mut Vec<Dispatch>),
}
struct ComputeBatch {
    label: Option<String>,
    timestamps: Option<Timestamps>,
    dispatch: Vec<Dispatch>,
}
impl ComputeBatch {
    fn encode(self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: self.label.as_deref(),
            timestamp_writes: self.timestamps.as_ref().map(|(set, start, end)| {
                wgpu::ComputePassTimestampWrites {
                    query_set: set,
                    beginning_of_pass_write_index: *start,
                    end_of_pass_write_index: *end,
                }
            }),
        });
        for cmd in self.dispatch {
            cmd.encode(&mut pass);
        }
    }
}
#[derive(Clone)]
pub(super) struct Slice {
    buffer: Buffer,
    range: Range<u64>,
}
impl Slice {
    fn owned(slice: BufferSlice<'_>) -> Self {
        Self {
            buffer: slice.buffer().clone(),
            range: slice.offset()..slice.offset() + slice.size(),
        }
    }
    fn borrow(&self) -> BufferSlice<'_> {
        self.buffer.slice(self.range.clone())
    }
}

pub(super) enum Draw {
    Pipeline(wgpu::RenderPipeline),
    Binding(u32, Option<wgpu::BindGroup>, smallvec::SmallVec<[u32; 4]>),
    Indices(Slice, wgpu::IndexFormat),
    Vertices(u32, Option<Slice>),
    Draw(Range<u32>, Range<u32>),
    Indexed(Range<u32>, i32, Range<u32>),
    Indirect(Buffer, u64),
    MultiIndirect(Buffer, u64, u32),
    CountedIndirect(Buffer, u64, Buffer, u64, u32),
    Stencil(u32),
    Scissor(u32, u32, u32, u32),
    Viewport(f32, f32, f32, f32, f32, f32),
    BeginStatistics(QuerySet, u32),
    EndStatistics,
    Timestamp(QuerySet, u32),
    PushDebug(String),
    PopDebug,
}
impl Draw {
    fn encode(self, pass: &mut wgpu::RenderPass<'_>) {
        match self {
            Self::Pipeline(pipeline) => pass.set_pipeline(&pipeline),
            Self::Binding(index, group, offsets) => {
                pass.set_bind_group(index, group.as_ref(), &offsets)
            }
            Self::Indices(slice, format) => pass.set_index_buffer(slice.borrow(), format),
            Self::Vertices(slot, slice) => {
                pass.set_vertex_buffer(slot, slice.as_ref().map(Slice::borrow))
            }
            Self::Draw(vertices, instances) => pass.draw(vertices, instances),
            Self::Indexed(indices, base, instances) => pass.draw_indexed(indices, base, instances),
            Self::Indirect(buffer, offset) => pass.draw_indexed_indirect(&buffer, offset),
            Self::MultiIndirect(buffer, offset, count) => {
                pass.multi_draw_indexed_indirect(&buffer, offset, count)
            }
            Self::CountedIndirect(buffer, offset, count_buffer, count_offset, max_count) => pass
                .multi_draw_indexed_indirect_count(
                    &buffer,
                    offset,
                    &count_buffer,
                    count_offset,
                    max_count,
                ),
            Self::Stencil(value) => pass.set_stencil_reference(value),
            Self::Scissor(x, y, width, height) => pass.set_scissor_rect(x, y, width, height),
            Self::Viewport(x, y, width, height, min_depth, max_depth) => {
                pass.set_viewport(x, y, width, height, min_depth, max_depth)
            }
            Self::BeginStatistics(queries, index) => {
                pass.begin_pipeline_statistics_query(&queries, index)
            }
            Self::EndStatistics => pass.end_pipeline_statistics_query(),
            Self::Timestamp(queries, index) => pass.write_timestamp(&queries, index),
            Self::PushDebug(label) => pass.push_debug_group(&label),
            Self::PopDebug => pass.pop_debug_group(),
        }
    }
}
impl Raster<'_> {
    pub(super) fn set_pipeline(&mut self, pipeline: &wgpu::RenderPipeline) {
        match self {
            Self::Live(pass) => pass.set_pipeline(pipeline),
            Self::Deferred(commands) => commands.push(Draw::Pipeline(pipeline.clone())),
        }
    }
    pub(super) fn set_bind_group(
        &mut self,
        index: u32,
        group: Option<&wgpu::BindGroup>,
        offsets: &[u32],
    ) {
        match self {
            Self::Live(pass) => pass.set_bind_group(index, group, offsets),
            Self::Deferred(commands) => commands.push(Draw::Binding(
                index,
                group.cloned(),
                smallvec::SmallVec::from_slice(offsets),
            )),
        }
    }
    pub(super) fn set_index_buffer(&mut self, slice: BufferSlice<'_>, format: wgpu::IndexFormat) {
        match self {
            Self::Live(pass) => pass.set_index_buffer(slice, format),
            Self::Deferred(commands) => commands.push(Draw::Indices(Slice::owned(slice), format)),
        }
    }
    pub(super) fn set_vertex_buffer(&mut self, slot: u32, slice: Option<BufferSlice<'_>>) {
        match self {
            Self::Live(pass) => pass.set_vertex_buffer(slot, slice),
            Self::Deferred(commands) => {
                commands.push(Draw::Vertices(slot, slice.map(Slice::owned)))
            }
        }
    }
    pub(super) fn draw(&mut self, vertices: Range<u32>, instances: Range<u32>) {
        match self {
            Self::Live(pass) => pass.draw(vertices, instances),
            Self::Deferred(commands) => commands.push(Draw::Draw(vertices, instances)),
        }
    }
    pub(super) fn draw_indexed(&mut self, indices: Range<u32>, base: i32, instances: Range<u32>) {
        match self {
            Self::Live(pass) => pass.draw_indexed(indices, base, instances),
            Self::Deferred(commands) => commands.push(Draw::Indexed(indices, base, instances)),
        }
    }
    pub(super) fn draw_indexed_indirect(&mut self, buffer: &Buffer, offset: u64) {
        match self {
            Self::Live(pass) => pass.draw_indexed_indirect(buffer, offset),
            Self::Deferred(commands) => commands.push(Draw::Indirect(buffer.clone(), offset)),
        }
    }
    pub(super) fn multi_draw_indexed_indirect(&mut self, buffer: &Buffer, offset: u64, count: u32) {
        match self {
            Self::Live(pass) => pass.multi_draw_indexed_indirect(buffer, offset, count),
            Self::Deferred(commands) => {
                commands.push(Draw::MultiIndirect(buffer.clone(), offset, count))
            }
        }
    }
    pub(super) fn multi_draw_indexed_indirect_count(
        &mut self,
        buffer: &Buffer,
        offset: u64,
        count_buffer: &Buffer,
        count_offset: u64,
        max_count: u32,
    ) {
        match self {
            Self::Live(pass) => pass.multi_draw_indexed_indirect_count(
                buffer,
                offset,
                count_buffer,
                count_offset,
                max_count,
            ),
            Self::Deferred(commands) => commands.push(Draw::CountedIndirect(
                buffer.clone(),
                offset,
                count_buffer.clone(),
                count_offset,
                max_count,
            )),
        }
    }
    pub(super) fn set_stencil_reference(&mut self, value: u32) {
        match self {
            Self::Live(pass) => pass.set_stencil_reference(value),
            Self::Deferred(commands) => commands.push(Draw::Stencil(value)),
        }
    }
    pub(super) fn set_scissor_rect(&mut self, x: u32, y: u32, width: u32, height: u32) {
        match self {
            Self::Live(pass) => pass.set_scissor_rect(x, y, width, height),
            Self::Deferred(commands) => commands.push(Draw::Scissor(x, y, width, height)),
        }
    }
    pub(super) fn set_viewport(
        &mut self,
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        min_depth: f32,
        max_depth: f32,
    ) {
        match self {
            Self::Live(pass) => pass.set_viewport(x, y, width, height, min_depth, max_depth),
            Self::Deferred(commands) => {
                commands.push(Draw::Viewport(x, y, width, height, min_depth, max_depth))
            }
        }
    }
    pub(super) fn begin_pipeline_statistics_query(&mut self, queries: &QuerySet, index: u32) {
        match self {
            Self::Live(pass) => pass.begin_pipeline_statistics_query(queries, index),
            Self::Deferred(commands) => {
                commands.push(Draw::BeginStatistics(queries.clone(), index))
            }
        }
    }
    pub(super) fn end_pipeline_statistics_query(&mut self) {
        match self {
            Self::Live(pass) => pass.end_pipeline_statistics_query(),
            Self::Deferred(commands) => commands.push(Draw::EndStatistics),
        }
    }
    pub(super) fn write_timestamp(&mut self, queries: &QuerySet, index: u32) {
        match self {
            Self::Live(pass) => pass.write_timestamp(queries, index),
            Self::Deferred(commands) => commands.push(Draw::Timestamp(queries.clone(), index)),
        }
    }
    pub(super) fn push_debug_group(&mut self, label: &str) {
        match self {
            Self::Live(pass) => pass.push_debug_group(label),
            Self::Deferred(commands) => commands.push(Draw::PushDebug(label.to_owned())),
        }
    }
    pub(super) fn pop_debug_group(&mut self) {
        match self {
            Self::Live(pass) => pass.pop_debug_group(),
            Self::Deferred(commands) => commands.push(Draw::PopDebug),
        }
    }
}

pub(super) enum Dispatch {
    Pipeline(wgpu::ComputePipeline),
    Binding(u32, Option<wgpu::BindGroup>, smallvec::SmallVec<[u32; 4]>),
    Groups(u32, u32, u32),
    Timestamp(QuerySet, u32),
    PushDebug(String),
    PopDebug,
}
impl Dispatch {
    fn encode(self, pass: &mut wgpu::ComputePass<'_>) {
        match self {
            Self::Pipeline(pipeline) => pass.set_pipeline(&pipeline),
            Self::Binding(index, group, offsets) => {
                pass.set_bind_group(index, group.as_ref(), &offsets)
            }
            Self::Groups(x, y, z) => pass.dispatch_workgroups(x, y, z),
            Self::Timestamp(queries, index) => pass.write_timestamp(&queries, index),
            Self::PushDebug(label) => pass.push_debug_group(&label),
            Self::PopDebug => pass.pop_debug_group(),
        }
    }
}
impl Compute<'_> {
    pub(super) fn set_pipeline(&mut self, pipeline: &wgpu::ComputePipeline) {
        match self {
            Self::Live(pass) => pass.set_pipeline(pipeline),
            Self::Deferred(commands) => commands.push(Dispatch::Pipeline(pipeline.clone())),
        }
    }
    pub(super) fn set_bind_group(
        &mut self,
        index: u32,
        group: Option<&wgpu::BindGroup>,
        offsets: &[u32],
    ) {
        match self {
            Self::Live(pass) => pass.set_bind_group(index, group, offsets),
            Self::Deferred(commands) => commands.push(Dispatch::Binding(
                index,
                group.cloned(),
                smallvec::SmallVec::from_slice(offsets),
            )),
        }
    }
    pub(super) fn dispatch_workgroups(&mut self, x: u32, y: u32, z: u32) {
        match self {
            Self::Live(pass) => pass.dispatch_workgroups(x, y, z),
            Self::Deferred(commands) => commands.push(Dispatch::Groups(x, y, z)),
        }
    }
    pub(super) fn write_timestamp(&mut self, queries: &QuerySet, index: u32) {
        match self {
            Self::Live(pass) => pass.write_timestamp(queries, index),
            Self::Deferred(commands) => commands.push(Dispatch::Timestamp(queries.clone(), index)),
        }
    }
    pub(super) fn push_debug_group(&mut self, label: &str) {
        match self {
            Self::Live(pass) => pass.push_debug_group(label),
            Self::Deferred(commands) => commands.push(Dispatch::PushDebug(label.to_owned())),
        }
    }
    pub(super) fn pop_debug_group(&mut self) {
        match self {
            Self::Live(pass) => pass.pop_debug_group(),
            Self::Deferred(commands) => commands.push(Dispatch::PopDebug),
        }
    }
}

struct TextureCopy {
    texture: wgpu::Texture,
    mip_level: u32,
    origin: wgpu::Origin3d,
    aspect: wgpu::TextureAspect,
}
impl TextureCopy {
    fn owned(info: wgpu::TexelCopyTextureInfo<'_>) -> Self {
        Self {
            texture: info.texture.clone(),
            mip_level: info.mip_level,
            origin: info.origin,
            aspect: info.aspect,
        }
    }
    fn borrow(&self) -> wgpu::TexelCopyTextureInfo<'_> {
        wgpu::TexelCopyTextureInfo {
            texture: &self.texture,
            mip_level: self.mip_level,
            origin: self.origin,
            aspect: self.aspect,
        }
    }
}
struct BufferCopy {
    buffer: Buffer,
    layout: wgpu::TexelCopyBufferLayout,
}
impl BufferCopy {
    fn owned(info: wgpu::TexelCopyBufferInfo<'_>) -> Self {
        Self {
            buffer: info.buffer.clone(),
            layout: info.layout,
        }
    }
    fn borrow(&self) -> wgpu::TexelCopyBufferInfo<'_> {
        wgpu::TexelCopyBufferInfo {
            buffer: &self.buffer,
            layout: self.layout,
        }
    }
}
impl NativeEncoder {
    pub(super) fn copy_buffer_to_buffer(
        &mut self,
        source: &Buffer,
        source_offset: u64,
        destination: &Buffer,
        destination_offset: u64,
        size: u64,
    ) {
        if let Some(commands) = &mut self.commands {
            let source = source.clone();
            let destination = destination.clone();
            commands.push(Command::Transfer(Box::new(move |encoder| {
                encoder.copy_buffer_to_buffer(
                    &source,
                    source_offset,
                    &destination,
                    destination_offset,
                    size,
                )
            })));
        } else {
            self.immediate.copy_buffer_to_buffer(
                source,
                source_offset,
                destination,
                destination_offset,
                size,
            );
        }
    }
    pub(super) fn clear_buffer(&mut self, buffer: &Buffer, offset: u64, size: Option<u64>) {
        if let Some(commands) = &mut self.commands {
            let buffer = buffer.clone();
            commands.push(Command::Transfer(Box::new(move |encoder| {
                encoder.clear_buffer(&buffer, offset, size)
            })));
        } else {
            self.immediate.clear_buffer(buffer, offset, size);
        }
    }
    pub(super) fn resolve_query_set(
        &mut self,
        queries: &QuerySet,
        range: Range<u32>,
        buffer: &Buffer,
        offset: u64,
    ) {
        if let Some(commands) = &mut self.commands {
            let queries = queries.clone();
            let buffer = buffer.clone();
            commands.push(Command::Transfer(Box::new(move |encoder| {
                encoder.resolve_query_set(&queries, range, &buffer, offset)
            })));
        } else {
            self.immediate
                .resolve_query_set(queries, range, buffer, offset);
        }
    }
    pub(super) fn write_timestamp(&mut self, queries: &QuerySet, index: u32) {
        if let Some(commands) = &mut self.commands {
            let queries = queries.clone();
            commands.push(Command::Transfer(Box::new(move |encoder| {
                encoder.write_timestamp(&queries, index)
            })));
        } else {
            self.immediate.write_timestamp(queries, index);
        }
    }
    pub(super) fn push_debug_group(&mut self, label: &str) {
        if let Some(commands) = &mut self.commands {
            let label = label.to_owned();
            commands.push(Command::Transfer(Box::new(move |encoder| {
                encoder.push_debug_group(&label)
            })));
        } else {
            self.immediate.push_debug_group(label);
        }
    }
    pub(super) fn pop_debug_group(&mut self) {
        if let Some(commands) = &mut self.commands {
            commands.push(Command::Transfer(Box::new(move |encoder| {
                encoder.pop_debug_group()
            })));
        } else {
            self.immediate.pop_debug_group();
        }
    }
    pub(super) fn copy_texture_to_texture(
        &mut self,
        source: wgpu::TexelCopyTextureInfo<'_>,
        destination: wgpu::TexelCopyTextureInfo<'_>,
        size: Extent3d,
    ) {
        if let Some(commands) = &mut self.commands {
            let source = TextureCopy::owned(source);
            let destination = TextureCopy::owned(destination);
            commands.push(Command::Transfer(Box::new(move |encoder| {
                encoder.copy_texture_to_texture(source.borrow(), destination.borrow(), size)
            })));
        } else {
            self.immediate
                .copy_texture_to_texture(source, destination, size);
        }
    }
    pub(super) fn copy_buffer_to_texture(
        &mut self,
        source: wgpu::TexelCopyBufferInfo<'_>,
        destination: wgpu::TexelCopyTextureInfo<'_>,
        size: Extent3d,
    ) {
        if let Some(commands) = &mut self.commands {
            let source = BufferCopy::owned(source);
            let destination = TextureCopy::owned(destination);
            commands.push(Command::Transfer(Box::new(move |encoder| {
                encoder.copy_buffer_to_texture(source.borrow(), destination.borrow(), size)
            })));
        } else {
            self.immediate
                .copy_buffer_to_texture(source, destination, size);
        }
    }
    pub(super) fn copy_texture_to_buffer(
        &mut self,
        source: wgpu::TexelCopyTextureInfo<'_>,
        destination: wgpu::TexelCopyBufferInfo<'_>,
        size: Extent3d,
    ) {
        if let Some(commands) = &mut self.commands {
            let source = TextureCopy::owned(source);
            let destination = BufferCopy::owned(destination);
            commands.push(Command::Transfer(Box::new(move |encoder| {
                encoder.copy_texture_to_buffer(source.borrow(), destination.borrow(), size)
            })));
        } else {
            self.immediate
                .copy_texture_to_buffer(source, destination, size);
        }
    }
}

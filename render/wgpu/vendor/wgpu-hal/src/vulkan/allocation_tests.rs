use alloc::sync::Arc;
use ash::vk;
use core::sync::atomic::{AtomicUsize, Ordering};

use super::{Device, Instance};
use crate::{Adapter as _, Device as _, Instance as _, OpenDevice};

static BUFFER_BINDS: AtomicUsize = AtomicUsize::new(0);
static IMAGE_BINDS: AtomicUsize = AtomicUsize::new(0);

/// Only the private device's two bind calls fail. All creation, allocation and
/// destruction calls still reach Vulkan.
extern "system" fn fail_buffer_bind(
    _: vk::Device,
    _: vk::Buffer,
    _: vk::DeviceMemory,
    _: vk::DeviceSize,
) -> vk::Result {
    BUFFER_BINDS.fetch_add(1, Ordering::Relaxed);
    vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
}

extern "system" fn fail_image_bind(
    _: vk::Device,
    _: vk::Image,
    _: vk::DeviceMemory,
    _: vk::DeviceSize,
) -> vk::Result {
    IMAGE_BINDS.fetch_add(1, Ordering::Relaxed);
    vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
}

#[derive(Debug, PartialEq, Eq)]
struct Usage {
    allocated: u64,
    buffer_bytes: isize,
    texture_bytes: isize,
    buffers: isize,
    textures: isize,
}

fn usage(device: &Device) -> Usage {
    let counters = device.get_internal_counters();
    Usage {
        allocated: device
            .generate_allocator_report()
            .unwrap()
            .total_allocated_bytes,
        buffer_bytes: counters.buffer_memory.read(),
        texture_bytes: counters.texture_memory.read(),
        buffers: counters.buffers.read(),
        textures: counters.textures.read(),
    }
}

#[test]
#[ignore = "needs a native Vulkan device and the wgpu-types/counters feature"]
fn failed_memory_binds_release_allocations_and_leave_counters_balanced() {
    // No surface or submitted commands. Dropping the queue leaves exclusive
    // ownership of the device's dispatch table for the duration of the test.
    let instance = unsafe {
        Instance::init(&crate::InstanceDescriptor {
            name: "bind failure cleanup",
            flags: wgt::InstanceFlags::empty(),
            memory_budget_thresholds: wgt::MemoryBudgetThresholds::default(),
            backend_options: wgt::BackendOptions::default(),
            telemetry: None,
            display: None,
        })
    }
    .unwrap();
    let exposed = unsafe { instance.enumerate_adapters(None) }
        .into_iter()
        .next()
        .unwrap();
    std::eprintln!("Vulkan test adapter: {:?}", exposed.info);
    let OpenDevice { mut device, queue } = unsafe {
        exposed.adapter.open(
            wgt::Features::empty(),
            &wgt::Limits::default(),
            &wgt::MemoryHints::default(),
        )
    }
    .unwrap();
    drop(queue);

    let buffer = crate::BufferDescriptor {
        label: Some("bind failure buffer"),
        size: 8192,
        usage: wgt::BufferUses::COPY_DST,
        memory_flags: crate::MemoryFlags::empty(),
    };
    let texture = crate::TextureDescriptor {
        label: Some("bind failure texture"),
        size: wgt::Extent3d {
            width: 16,
            height: 16,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgt::TextureDimension::D2,
        format: wgt::TextureFormat::Rgba8Unorm,
        usage: wgt::TextureUses::COPY_DST,
        memory_flags: crate::MemoryFlags::empty(),
        view_formats: alloc::vec![],
    };
    let before = usage(&device);
    let shared = Arc::get_mut(&mut device.shared).unwrap();
    let original = shared.raw.clone();
    let mut dispatch = original.fp_v1_0().clone();
    dispatch.bind_buffer_memory = fail_buffer_bind;
    dispatch.bind_image_memory = fail_image_bind;
    shared.raw = ash::Device::from_parts_1_3(
        original.handle(),
        dispatch,
        original.fp_v1_1().clone(),
        original.fp_v1_2().clone(),
        original.fp_v1_3().clone(),
    );

    assert!(matches!(
        unsafe { device.create_buffer(&buffer) },
        Err(crate::DeviceError::OutOfMemory)
    ));
    let after_buffer_error = usage(&device);
    assert!(matches!(
        unsafe { device.create_texture(&texture) },
        Err(crate::DeviceError::OutOfMemory)
    ));
    let after_texture_error = usage(&device);
    assert_eq!(BUFFER_BINDS.load(Ordering::Relaxed), 1);
    assert_eq!(IMAGE_BINDS.load(Ordering::Relaxed), 1);
    Arc::get_mut(&mut device.shared).unwrap().raw = original;

    // Retry on the same real device. Both resources can be destroyed
    // immediately because nothing has submitted work that references them.
    let buffer = unsafe { device.create_buffer(&buffer) }.unwrap();
    let texture = unsafe { device.create_texture(&texture) }.unwrap();
    // wgpu-core registers a successfully created HAL texture before use.
    unsafe { device.add_raw_texture(&texture) };
    let during = usage(&device);
    assert!(during.allocated > before.allocated);
    assert!(
        during.buffer_bytes > before.buffer_bytes && during.texture_bytes > before.texture_bytes
    );
    unsafe {
        device.destroy_texture(texture);
        device.destroy_buffer(buffer);
    }
    let after_retry = usage(&device);
    assert_eq!(
        [&after_buffer_error, &after_texture_error, &after_retry],
        [&before; 3]
    );
}

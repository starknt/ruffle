# Ruffle native GPU patches

Vendored from the crates.io `wgpu-hal` 30.0.1 package (upstream commit
`40f4a34ebaf56f9a046231f54125ad046239d3f3`). Keep its MIT/Apache-2.0 licenses and version.

The fork uses native window handles, GL/GLES contexts and thread-safe resources.
Its GLES backend supports EGL and WGL. Keep these native paths when updating the vendor.

`src/gles/adapter.rs` derives
`SHADER_BINDING_LAYOUT` from Naga's `Version::supports_explicit_locations()`.
A desktop GL 3.3 driver may advertise compute extensions while Naga emits GLSL
330 without explicit bindings. Using compute support to skip program remapping
leaves every uniform block/sampler at binding 0 and renders blank images.

Regression: `surface::tests::native_gl_renders_geometry_and_uploaded_bitmaps_with_exact_pixels`
in `render/wgpu/src/surface/tests.rs`, explicitly run with `--ignored` on native GL.
The original crate fails exact red/blue pixels; this patch must pass without
changing shader arithmetic, pixel tolerances or GPU backends. Retire this capability
correction when an adopted upstream version includes it.

On Linux NVIDIA Vulkan, `RUFFLE_VK_POOL_TRIM=reset` requests a release reset
after the device has retired high-use command pools and returned to lighter
work. `buffers` also frees excess command buffers in batches. The `pool`
experiment reserves 512 primary command buffers in a new pool for the same
queue family before destroying the fully retired pool. If either allocation
fails the encoder keeps the old pool and its buffers. The `split` experiment
keeps the first 1280 buffers in their original pool and allocates the rest
from a second pool for the same queue family. A quiet period reclaims that
second pool. The next burst can immediately record into the original buffers.
Other settings use the upstream pool reuse policy. The device tracks retired encoders weakly.
Recording, retirement and destruction take exclusive ownership of the buffer
list before accessing the pool. The runtime reports successful release resets
as well as explicitly freed handles, whole pools reclaimed and the number of
buffers available for immediate reuse after each such reclamation.

The ignored real-device test
`retired_vulkan_pool_can_be_reclaimed_and_reused_while_another_encoder_is_active`
exercises submissions, reuse, cancellation and destruction under Vulkan validation.

## Vulkan buffer and texture bind failures

When Vulkan rejects a memory bind, the device destroys the unbound buffer or
image and returns its suballocation to `gpu-allocator`. Texture byte accounting
starts after a successful bind. This lets the caller retry on the same device
with the previous live allocation totals intact.

The native regression makes both bind calls return out-of-device-memory on a
private device, then restores normal binding and checks a successful create
and destroy. On the RTX 5060 Laptop (620.70.06), the original path retained
8,192 buffer bytes and 1,024 texture bytes after the failures. The corrected
path restored the original live allocation and object counts after each
failure and after the retry. From the Ruffle checkout, the test runs with

```sh
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json \
  cargo test --manifest-path render/wgpu/vendor/wgpu-hal/Cargo.toml --locked \
    --features vulkan,wgpu-types/counters --lib \
    failed_memory_binds_release_allocations_and_leave_counters_balanced -- --ignored
```

# Native performance corpus

Build `native-perf` with `cargo build -p tests --no-default-features --features
imgtests --bin native-perf --profile dist`. Compile fixtures separately using
`cargo run -p tests --bin tests -- compile native_perf`. Keep the resulting
executables, their hashes, manifest and SWFs fixed during comparisons.

Example, from the Ruffle root:

```sh
target/dist/native-perf --manifest tests/perf/native.toml --case sparse_blend \
  --output /tmp/sparse-blend.jsonl
python3 tools/native_perf.py --baseline /absolute/baseline --candidate /absolute/candidate \
  --manifest tests/perf/native.toml --output /absolute/new-results --case sparse_blend
```

Each invocation runs one workload in a fresh process. The target has no capture
buffer, the queue is bounded to two in-flight frames, and `completedNs` includes
the final GPU wait. GPU samples retain their source frame IDs. This is frame
service time/throughput, not display presentation FPS. Setup, warmup and measured
work are separate. Raster correctness belongs to the image regression suite.

`--backend` selects vulkan/metal/dx12/gl; unsupported devices fail explicitly.
RSS is currently collected on Linux; missing RSS on other systems is null and
cannot pass the memory acceptance gate. `phaseNs` values overlap and must not be
summed. No profiling results are an ActionScript compatibility reference.

Five alternating AB/BA pairs are required by the evaluator. Use `--phase
renderTree` for snapshot work, `--phase avm2` for PIC work, and `--control` for
workloads which should not speed up but must not regress. Existing image and
AVM regression fixtures provide independent semantic references.

For Linux Vulkan and GL runs, the evaluator gives each process an empty NVIDIA
and Mesa shader disk cache. This includes cold shader compilation in both peak
RSS measurements. The cache policy is recorded in `builds.json`.

The load/unload case performs one cycle every 12 frames, so the default 1200
measured frames include 100 cycles. Its tiny `child.swf` is the repository's
existing `visual/blend_modes/multiply/test.swf`, not an external download.

For a 30-minute same-process cache lifetime soak, compile
`native_perf/cache_soak` and run:

```sh
target/dist/native-perf --manifest tests/perf/soak.toml --case cache_soak \
  --warmup 120 --frames 108000 --pace-fps 60 --output /absolute/soak.jsonl
```

The loader's child supplies a static subtree, sealed property calls, blend
targets and an alpha mask. On each load the parent displays the static subtree
beside the Loader so it can enter the retained-command cache, and detaches it
before reloading every 120 frames (900 measured cycles). Pacing
is outside the per-frame CPU timer. The evaluator rejects paced traces for
throughput comparisons. Validate that snapshot/PIC/mask/blend counters are
nonzero, GPU samples have full coverage, and RSS reaches a stable plateau.

`--profile-off` disables measurement hooks in the runner while retaining all
engine optimizations. Both binaries must use the same instrumentation mode.
Comparing profiling on versus off measures enabled instrumentation cost; it
does not prove the cost of disabled hooks. That requires an otherwise identical
reference build with the hooks removed and both runners using `--profile-off`.

Native WGPU acceptance uses schema 2 traces. The session records a unique process
identity, driver, viewport, scale, quality/MSAA, timestamp features and a SHA-256
of the executed workload assets and settings. Comparisons require matching
settings on the same driver and adapter, release builds without AVM debug,
at least 120 warmup and 1,200 measured frames, five fresh AB/BA pairs, complete
GPU frame coverage and process peak RSS. For each process the evaluator orders
GPU stage completion timestamps (`stageEndNs`) by source frame ID. With N
intervals, 1% Low FPS equals one billion divided by the mean nanoseconds of the
longest ceil(N / 100) intervals. A 1,200-frame run supplies 1,199 intervals and
12 tail samples. This includes idle time between stages.

A candidate qualifies when its paired median completed-frame throughput and
1% Low FPS rise and its paired median frame-interval P95 falls. Any positive
improvement counts. The report includes the target phase P95, CPU and GPU
tails and worst paired RSS growth. `--phase gpu` selects whole-frame GPU work,
and `--phase preparation` selects owner-thread preparation. Historical traces
without stage end times remain readable and cannot qualify a candidate.
The separate `--control` regression check applies its 3% tolerance to frame
interval P95 growth and 1% Low FPS loss as well as its other timing limits.
It also checks the 5% peak RSS bound and requires complete interval measurements.
Use `--compare-bitmap-bindings --case ordered_bitmaps --phase gpu` to compare
explicit slots and binding arrays with the same device features and executable.
For a full filtered bitmap cache, pass the same executable as baseline and
candidate and use `--case blur_color_matrix --compare-filter-cache-transfer
--phase "gpu:Copy filtered to CAB"`. The runner selects drawing or texture
copying with `RUFFLE_FILTER_CACHE_TRANSFER` and checks the corresponding
`filter_cache_draw_copies` or `filter_cache_transfers` count on every measured
frame. Partial updates have their own bounded copies. Keep the completed-frame
and window measurements separate when testing this path in a player.
Absent, orphan or duplicate GPU identities never become zero-time measurements.

The `bitmap_grid_scan` case draws a new 960 × 560 bitmap each frame and verifies
8,400 ActionScript `getPixel32` results. The upper-left square turns red and the
SWF reports a trace if a result is wrong. Run the same SWF on the same Vulkan
adapter with `RUFFLE_BITMAP_GRID=0` and `RUFFLE_BITMAP_GRID=1` to compare
regional reads with GPU gathering. The Aola capture profile records
`bitmapReadbacks`, `bitmapReadbackBytes`, `bitmapReadbackNs` and
`renderWork.bitmap_grid_dispatches` per frame. Exclude the first two frames
when comparing steady scan times, and compare the decoded RGBA for every frame.

The Aola shared stage enables this gather by default on the tested Linux Vulkan
Radeon 780M and RTX 5060 Laptop PCI IDs when the device grants the required
limits. The former uses segmented immutable bitmap residency and draw
writeback, the latter LRU and transfer writeback. The standalone renderer used
by `native-perf` takes the explicit settings above. On either host
`RUFFLE_BITMAP_GRID=0`, `RUFFLE_BITMAP_RESIDENCY=lru` and
`RUFFLE_FILTER_CACHE_TRANSFER=0` select the original paths independently.

`static_tree`, `translated_tree` and `dirty_1_percent` contain 50 groups of
40 identical rectangles. The translation case moves only the root by one
pixel. The partial-update case moves 20 children per frame.

`stageCacheEncode` measures stage bitmap-cache encoding on both direct submission
and packet capture. `cache_redraws` counts display-list recordings in the VM.
For a successfully encoded stage, `cache_encode_entries` is the sum of
`cache_unchanged_skips`, `filtered_tile_hits`, `cache_partial_redraws` and
`cache_full_redraws`. A filter halo that expands the input to the whole target
counts as a full redraw.

Compare the same binary with `RUFFLE_PLACEOBJECT_SAME_VALUE=0` and `=1` to
measure parent invalidations from repeated timeline matrix and color values.
The default is `0`. `place_same_matrix_notifications` and
`place_same_color_notifications` count eligible notifications.
`place_same_parent_cache_dirties` counts those that dirty an existing clean
immediate-parent raster in the control. `place_same_parent_cache_preserved`
counts notifications arriving while such a raster remains clean in the
candidate. Several notifications can refer to the same raster before its next
draw. Compare actual recordings, redraw outcomes and pixels as well.

`nativeNs.preparation` measures owner-thread CPU preparation and joining, excluding
GPU publication; it does not sum worker durations. `nativeResources` reports the
shared device's logical states, resource classes, retry/failure and worker counts.
Driver allocator allocated/reserved bytes are sampled separately under `allocator`
and `allocatorAfterDrain`; unsupported allocator reports remain null. Named GPU
`phaseNs` query durations are inclusive, and nested scopes must not be summed as
frame time. `work.native_*` counts calls actually forwarded after state suppression.

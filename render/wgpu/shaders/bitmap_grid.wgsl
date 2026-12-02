struct Grid {
    origin: vec2<u32>,
    size: vec2<u32>,
    step: u32,
}

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var<uniform> grid: Grid;
@group(0) @binding(2) var<storage, read_write> result: array<u32>;

@compute @workgroup_size(8, 8)
fn gather(@builtin(global_invocation_id) id: vec3<u32>) {
    if all(id.xy < grid.size) {
        let texel = textureLoad(source, vec2<i32>(grid.origin + id.xy * grid.step), 0);
        result[id.y * grid.size.x + id.x] = pack4x8unorm(texel);
    }
}

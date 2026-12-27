// Run `recover` once per cell in a horizontal slice over flat ground. It updates the
// density in place and records how far each cell remains from normal.

import gale_physics::effects::mist::{MistLayer, mist_density, mist_refill};

struct Slice {
    // Total wind displacement along x and z in the layer's length units.
    drift: vec2f,
    // Distance above flat ground in the same units.
    height: f32,
    // Cell width in the same units.
    spacing: f32,
    dt: f32,
    @align(16) layer: MistLayer,
}

@group(0) @binding(0) var<uniform> slice: Slice;
@group(0) @binding(1) var<storage, read_write> densities: array<f32>;
// Use these signed density differences as `smoke` in `gas_lift`.
@group(0) @binding(2) var<storage, read_write> differences: array<f32>;

@compute @workgroup_size(8, 8)
fn recover(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) groups: vec3u) {
    let i = id.x + 8u * groups.x * id.y;
    let place = (vec2f(id.xy) + 0.5) * slice.spacing;
    let normal = mist_density(place, slice.height, slice.drift, slice.layer);
    densities[i] = mist_refill(densities[i], normal, slice.layer, slice.dt);
    differences[i] = densities[i] - normal;
}

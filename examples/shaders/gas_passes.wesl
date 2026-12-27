//! Measure rotation and balance the air entering and leaving each smoke or mist cell.
//!
//! Run `measure_spin` after moving the gas and `measure_outflow` after applying forces.
//! For each pressure sweep, run `relax` with `parity` 0 and then 1. Finish with one
//! `release` pass. See `demo/gas_grid.js` for the full sequence.
//!
//! Use equally sized textures and run one invocation per cell. Keep the pressure between
//! steps.

import gale_physics::solvers::gas::{gas_release, gas_velocity};
import nibe_gpu::diff::stencil::{central_curl_3d, face_divergence_3d, face_gradient_3d};
import nibe_gpu::numerics::poisson::relax_poisson_3d;
import package::gas_grid::{is_outer, step_along, touches_inside};

// Match the positive cell width in metres used to move the gas.
override spacing = 1.0;

// Select cells by the sum of their indices. Use 0 for even sums and 1 for odd sums.
override parity: u32 = 0;

// A multiplier between 1 and 2 can reduce the number of pressure sweeps needed.
override relaxation = 1.7;

// Interpolate linearly and clamp samples at the texture edges.
@group(0) @binding(1) var smooth_sampler: sampler;
// Signed air speeds in m/s across the low x, y and z faces, in that order.
@group(0) @binding(2) var velocity: texture_3d<f32>;
// RGB gives the open fraction of the low x, y and z faces. A solid wall gives 0 and a
// fully open face gives 1. Alpha gives the gas expansion rate in cell volumes per second.
// Set it to zero for smoke and mist.
@group(0) @binding(5) var walls: texture_3d<f32>;
// Net flow out of the cell minus the flow needed for expansion, in cell volumes per
// second. A negative value means air is building up in the cell.
@group(0) @binding(6) var outflow: texture_3d<f32>;
@group(0) @binding(7) var pressure: texture_3d<f32>;

@group(0) @binding(8) var velocity_out: texture_storage_3d<rgba16float, write>;
// RGB stores the curl vector, which points along the axis of rotation. Alpha stores its
// length in inverse seconds.
@group(0) @binding(11) var spin_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(12) var outflow_out: texture_storage_3d<r32float, write>;
@group(0) @binding(13) var pressure_in_place: texture_storage_3d<r32float, read_write>;

// Find how the air turns around each cell centre from the six neighbouring velocities.
@compute @workgroup_size(4, 4, 4)
fn measure_spin(@builtin(global_invocation_id) cell: vec3u) {
    let centre = vec3f(cell) + 0.5;
    let x = vec3f(1.0, 0.0, 0.0);
    let curl = central_curl_3d(
        gas_velocity(velocity, smooth_sampler, centre - x),
        gas_velocity(velocity, smooth_sampler, centre + x),
        gas_velocity(velocity, smooth_sampler, centre - x.yxz),
        gas_velocity(velocity, smooth_sampler, centre + x.yxz),
        gas_velocity(velocity, smooth_sampler, centre - x.yzx),
        gas_velocity(velocity, smooth_sampler, centre + x.yzx),
        vec3f(spacing),
    );
    textureStore(spin_out, cell, vec4f(curl, length(curl)));
}

// Find how much flow the pressure needs to correct in each inner cell. Subtract incoming
// flow from outgoing flow, then subtract expansion so the gas still has room to grow.
@compute @workgroup_size(4, 4, 4)
fn measure_outflow(@builtin(global_invocation_id) cell: vec3u) {
    if is_outer(cell, textureDimensions(velocity)) {
        return;
    }
    let high = vec3f(
        textureLoad(velocity, cell + step_along(0), 0).x,
        textureLoad(velocity, cell + step_along(1), 0).y,
        textureLoad(velocity, cell + step_along(2), 0).z,
    );
    let net = face_divergence_3d(textureLoad(velocity, cell, 0).xyz, high, vec3f(spacing));
    let swelling = textureLoad(walls, cell, 0).w;
    textureStore(outflow_out, cell, vec4f(net - swelling, 0.0, 0.0, 0.0));
}

// Update pressure in alternating cells so each neighbour's pressure stays fixed
// throughout this pass.
@compute @workgroup_size(4, 4, 4)
fn relax(@builtin(global_invocation_id) cell: vec3u) {
    if is_outer(cell, textureDimensions(pressure_in_place)) || (cell.x + cell.y + cell.z) % 2u != parity {
        return;
    }
    var low: vec3f;
    var high: vec3f;
    var high_open: vec3f;
    for (var axis = 0u; axis < 3u; axis++) {
        let next = step_along(axis);
        low[axis] = textureLoad(pressure_in_place, cell - next).x;
        high[axis] = textureLoad(pressure_in_place, cell + next).x;
        high_open[axis] = textureLoad(walls, cell + next, 0)[axis];
    }
    let relaxed = relax_poisson_3d(
        textureLoad(pressure_in_place, cell).x,
        low,
        high,
        textureLoad(walls, cell, 0).xyz,
        high_open,
        textureLoad(outflow, cell, 0).x,
        vec3f(spacing),
        relaxation,
    );
    textureStore(pressure_in_place, cell, vec4f(relaxed, 0.0, 0.0, 0.0));
}

// Use the pressure difference across each face to adjust the air speed through its open
// portion.
@compute @workgroup_size(4, 4, 4)
fn release(@builtin(global_invocation_id) cell: vec3u) {
    var air = textureLoad(velocity, cell, 0).xyz;
    if any(touches_inside(cell, textureDimensions(velocity))) {
        let below = vec3u(max(vec3i(cell) - 1, vec3i(0)));
        let low = vec3f(
            textureLoad(pressure, vec3u(below.x, cell.yz), 0).x,
            textureLoad(pressure, vec3u(cell.x, below.y, cell.z), 0).x,
            textureLoad(pressure, vec3u(cell.xy, below.z), 0).x,
        );
        let gradient = face_gradient_3d(textureLoad(pressure, cell, 0).x, low, vec3f(spacing));
        air = gas_release(air, gradient, textureLoad(walls, cell, 0).xyz);
    }
    textureStore(velocity_out, cell, vec4f(air, 0.0));
}

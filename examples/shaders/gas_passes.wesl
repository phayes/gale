//! Measure rotation and balance the air entering and leaving each smoke or mist cell.
//!
//! Run `measure_spin` after moving the gas and `measure_outflow` after applying forces. Then
//! update the pressure with a few `relax_blocks` passes and finish with one `release` pass. Fire
//! also runs `gather_error` and `relax_coarse`, and `correct_blocks` in place of the first
//! `relax_blocks`. `gale_gpu::solvers::gas_pressure` explains these passes and
//! `demo/gas_grid.js` shows the full sequence.
//!
//! Use equally sized textures and keep the pressure between steps.

import gale_gpu::solvers::gas::{gas_inner_faces, gas_is_outside, gas_release, gas_velocity};
import gale_gpu::solvers::gas_pressure::{
    GasPressureCells,
    GasPressureSettings,
    gas_pressure_correct,
    gas_pressure_gather,
    gas_pressure_relax,
    gas_pressure_relax_coarse
};
import nibe_gpu::diff::stencil::{central_curl_3d, face_divergence_3d, face_gradient_3d};
import package::gas_grid::step_along;

// Positive cell width in metres. Match the width used to move the gas.
override spacing = 1.0;

// Number of cells to move the blocks towards the origin. Use 0 and 4 in turn.
override shift: u32 = 0;

// Number of times that a pass updates every cell of a block.
override sweeps: u32 = 4;

// Between 1 and 2. Values above 1 go further with each update and usually need fewer passes.
override relaxation = 1.5;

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
// Pressure to add from the coarse grid.
@group(0) @binding(9) var correction: texture_3d<f32>;

@group(0) @binding(8) var velocity_out: texture_storage_3d<rgba16float, write>;
// RGB stores the curl vector, which points along the axis of rotation. Alpha stores its
// length in inverse seconds.
@group(0) @binding(11) var spin_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(12) var outflow_out: texture_storage_3d<r32float, write>;
@group(0) @binding(13) var pressure_out: texture_storage_3d<r32float, write>;
@group(0) @binding(14) var walls_out: texture_storage_3d<rgba16float, write>;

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
    if gas_is_outside(cell, textureDimensions(velocity)) {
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

fn pressure_settings() -> GasPressureSettings {
    return GasPressureSettings(spacing, shift, sweeps, relaxation);
}

fn store_pressure(updated: GasPressureCells) {
    for (var i = 0; i < 2; i++) {
        if updated.in_grid[i] {
            textureStore(pressure_out, updated.first + vec3i(0, 0, i), vec4f(updated.pressure[i]));
        }
    }
}

// Update the pressure in one block of cells.
@compute @workgroup_size(8, 8, 4)
fn relax_blocks(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) index: u32) {
    store_pressure(gas_pressure_relax(walls, outflow, pressure, pressure_settings(), group, index));
}

// Prepare the coarse grid from the flow that the pressure doesn't balance yet.
@compute @workgroup_size(4, 4, 4)
fn gather_error(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) index: u32) {
    let cell = gas_pressure_gather(walls, outflow, pressure, spacing, group, index);
    if index == 0u {
        textureStore(walls_out, group, vec4f(cell.walls, 0.0));
        textureStore(outflow_out, group, vec4f(cell.outflow));
        textureStore(pressure_out, group, vec4f(0.0));
    }
}

// Update the pressure in one block of the coarse grid.
@compute @workgroup_size(8, 8, 4)
fn relax_coarse(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) index: u32) {
    store_pressure(gas_pressure_relax_coarse(walls, outflow, pressure, pressure_settings(), group, index));
}

// Add the coarse pressure to one block of cells, then update it.
@compute @workgroup_size(8, 8, 4)
fn correct_blocks(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) index: u32) {
    store_pressure(gas_pressure_correct(walls, outflow, pressure, correction, pressure_settings(), group, index));
}

// Use the pressure difference across each face to adjust the air speed through its open
// portion.
@compute @workgroup_size(4, 4, 4)
fn release(@builtin(global_invocation_id) cell: vec3u) {
    var air = textureLoad(velocity, cell, 0).xyz;
    if any(gas_inner_faces(cell, textureDimensions(velocity))) {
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

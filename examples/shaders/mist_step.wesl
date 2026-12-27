//! Advance ground mist by one fixed step on a grid that follows the walker. Use the same
//! bindings as `smoke_step`. On the first step, set `shift` larger than the grid to
//! start with undisturbed mist.
//!
//! Run `move_gas`, `measure_spin` and `push_gas` in order, then balance the flow. The
//! shared `gas_passes` shader measures rotation and handles the flow correction.

import gale_physics::solvers::gas::{gas_open, gas_wall};
import package::gas_grid::{step_along, swirl_push, touches_inside};
import package::mist_scene::{MistStep, move_cell, settle_cell, settling_lift, solid_surface, world_position};

@group(0) @binding(0) var<uniform> scene: MistStep;
@group(0) @binding(1) var smooth_sampler: sampler;
// Signed air speeds in m/s across the low x, y and z faces, in that order.
@group(0) @binding(2) var velocity: texture_3d<f32>;
// Read mist density from the red channel.
@group(0) @binding(3) var gas: texture_3d<f32>;
// Local rotation and its strength from `measure_spin`.
@group(0) @binding(4) var spin: texture_3d<f32>;

@group(0) @binding(8) var velocity_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(9) var gas_out: texture_storage_3d<rgba16float, write>;
// Store the open share of each low face, from 0 for blocked to 1 for fully open.
@group(0) @binding(10) var walls_out: texture_storage_3d<rgba16float, write>;

// Boost only curls stronger than this threshold in inverse seconds. This brings out the
// walker's wake without amplifying tiny ripples in calm air.
const weakest_swirl = 1.0;

// Carry mist and air into the shifted grid and supply fresh mist at its edges.
@compute @workgroup_size(4, 4, 4)
fn move_gas(@builtin(global_invocation_id) cell: vec3u) {
    let moved = move_cell(scene, velocity, gas, smooth_sampler, cell);
    textureStore(velocity_out, cell, vec4f(moved.air, 0.0));
    textureStore(gas_out, cell, vec4f(moved.density, 0.0, 0.0, 0.0));
}

// Update the density and let the walker, swirling air and excess mist change the flow.
@compute @workgroup_size(4, 4, 4)
fn push_gas(@builtin(global_invocation_id) cell: vec3u) {
    // For each face, find the open fraction and the speed of the obstacle across it.
    var solid: vec3f;
    var open: vec3f;
    for (var axis = 0u; axis < 3u; axis++) {
        let face = world_position(scene, vec3f(cell) + 0.5 - 0.5 * vec3f(step_along(axis)));
        let surface = solid_surface(scene, face);
        solid[axis] = surface.velocity[axis];
        open[axis] = gas_open(surface.distance, scene.spacing);
    }

    // Round to 16 bits now so the wall and pressure calculations agree.
    open = quantizeToF16(open);
    textureStore(walls_out, cell, vec4f(open, 0.0));

    // At the lowest row, use the cell itself as its lower neighbour.
    let own = settle_cell(scene, gas, cell);
    let below = settle_cell(scene, gas, vec3u(cell.x, max(cell.y, 1u) - 1u, cell.z));
    var push = swirl_push(spin, cell, scene.spacing, weakest_swirl, scene.material);
    push.y += settling_lift(scene, own, below);

    let inside = touches_inside(cell, textureDimensions(velocity));
    let pushed = select(vec3f(0.0), push, inside) * scene.dt;
    let air = gas_wall(textureLoad(velocity, cell, 0).xyz + pushed, solid, open);
    textureStore(velocity_out, cell, vec4f(air, 0.0));
    textureStore(gas_out, cell, vec4f(own.x, 0.0, 0.0, 0.0));
}

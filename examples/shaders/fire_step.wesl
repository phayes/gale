//! Advance the fire by one fixed step. Run `move_gas`, then `measure_spin` from `gas_passes`,
//! then `push_gas`. Allow for gas expansion when balancing the flow.
//!
//! Run `measure_outflow` from `gas_passes`, then use `gas_balance` to find the pressure.
//! Finish with `release` from `gas_passes` to adjust the air speeds.
//!
//! Use the same textures, sampler settings and dispatch sizes as for `smoke_step`.

import gale_gpu::solvers::gas::{
    gas_departure,
    gas_inner_faces,
    gas_is_outside,
    gas_lift,
    gas_move_velocity,
    gas_open,
    gas_wall
};
import package::fire_scene::{FireSettings, burn_cell, world_position};
import package::gas_grid::{step_along, swirl_push};
import package::smoke_scene::solid_surface;

@group(0) @binding(0) var<uniform> scene: FireSettings;
@group(0) @binding(1) var smooth_sampler: sampler;
// RGB gives signed air speeds in m/s through the faces at the lowest x, y and z of the
// cell.
@group(0) @binding(2) var velocity: texture_3d<f32>;
// Read smoke density, temperature above ambient in kelvin, fuel and the fraction of
// oxygen used from RGBA, in that order.
@group(0) @binding(3) var gas: texture_3d<f32>;
// `measure_spin` gives the direction and strength of the local rotation.
@group(0) @binding(4) var spin: texture_3d<f32>;

@group(0) @binding(8) var velocity_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(9) var gas_out: texture_storage_3d<rgba16float, write>;
// RGB gives the open fraction of the low x, y and z faces, from 0 for blocked to 1 for
// fully open. Alpha gives the gas expansion rate in cell volumes per second.
@group(0) @binding(10) var walls_out: texture_storage_3d<rgba16float, write>;

// Follow the air back one step to find its speed, direction and contents. Clear the
// outside cells and reset their velocity to the wind, except on faces shared with inner
// cells.
@compute @workgroup_size(4, 4, 4)
fn move_gas(@builtin(global_invocation_id) cell: vec3u) {
    let dims = textureDimensions(velocity);
    let moved = gas_move_velocity(velocity, smooth_sampler, cell, scene.air.spacing, scene.air.dt);
    let air = select(scene.air.wind, moved, gas_inner_faces(cell, dims));
    textureStore(velocity_out, cell, vec4f(air, 0.0));

    let from_uv = gas_departure(velocity, smooth_sampler, cell, scene.air.spacing, scene.air.dt);
    let carried = textureSampleLevel(gas, smooth_sampler, from_uv, 0.0);
    textureStore(gas_out, cell, select(carried, vec4f(0.0), gas_is_outside(cell, dims)));
}

// Burn the fuel and update the air speed as hot gas rises, swirls turn and the ball
// pushes air aside.
@compute @workgroup_size(4, 4, 4)
fn push_gas(@builtin(global_invocation_id) cell: vec3u) {
    // For each face, find the open fraction and the speed of the solid part across the
    // face.
    var solid: vec3f;
    var open: vec3f;
    for (var axis = 0u; axis < 3u; axis++) {
        let face = world_position(scene.air, vec3f(cell) + 0.5 - 0.5 * vec3f(step_along(axis)));
        let surface = solid_surface(scene.air, face);
        solid[axis] = surface.velocity[axis];
        open[axis] = gas_open(surface.distance, scene.air.spacing);
    }

    // Round to 16 bits now so the pressure passes use the same open fractions.
    open = quantizeToF16(open);
    let burnt = burn_cell(scene, gas, cell);
    textureStore(walls_out, cell, vec4f(open, burnt.expansion));
    textureStore(gas_out, cell, burnt.gas);

    // Average the gas on both sides of the bottom face to find the lift there. At grid
    // index `y = 0`, count the outside cell twice to avoid reading below the grid.
    let below = vec3u(cell.x, max(cell.y, 1u) - 1u, cell.z);
    let across = 0.5 * (burnt.gas + burn_cell(scene, gas, below).gas);
    var push = swirl_push(spin, cell, scene.air.spacing, 0.0, scene.air.material);
    push.y += gas_lift(across.x, across.y, scene.air.material);

    let inside = gas_inner_faces(cell, textureDimensions(velocity));
    let pushed = select(vec3f(0.0), push, inside) * scene.air.dt;
    let air = gas_wall(textureLoad(velocity, cell, 0).xyz + pushed, solid, open);
    textureStore(velocity_out, cell, vec4f(air, 0.0));
}

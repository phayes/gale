//! Advance the smoke and air by one fixed time step. Run `move_gas`, then `measure_spin`
//! from `gas_passes`, then `push_gas`.
//!
//! Run `measure_outflow` from `gas_passes`, then use `gas_balance` to find the pressure.
//! Finish with `release` from `gas_passes` to adjust the air speeds.
//!
//! Start with zeroed textures of equal size. Alternate between two velocity textures and
//! two gas textures so each pass writes to a separate output. Use linear filtering with
//! clamp-to-edge addressing and run one invocation per cell.

import gale_gpu::solvers::gas::{
    gas_departure,
    gas_fade,
    gas_inner_faces,
    gas_is_outside,
    gas_lift,
    gas_move_velocity,
    gas_open,
    gas_wall
};
import nibe_gpu::noise::gradient::gradient_noise_3d;
import package::gas_grid::{step_along, swirl_push};
import package::smoke_scene::{SmokeStep, solid_surface};

@group(0) @binding(0) var<uniform> scene: SmokeStep;
@group(0) @binding(1) var smooth_sampler: sampler;
// Signed speeds in m/s through the faces at the cell's lowest x, y and z, respectively.
@group(0) @binding(2) var velocity: texture_3d<f32>;
// Red holds smoke density. Green holds the temperature above ambient in kelvin.
@group(0) @binding(3) var gas: texture_3d<f32>;
// Local rotation and its strength from `measure_spin`.
@group(0) @binding(4) var spin: texture_3d<f32>;

@group(0) @binding(8) var velocity_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(9) var gas_out: texture_storage_3d<rgba16float, write>;
// Store the open share of each low face, from 0 for blocked to 1 for fully open.
@group(0) @binding(10) var walls_out: texture_storage_3d<rgba16float, write>;

// Convert a position in cell widths from the grid origin to world coordinates in metres.
fn world(point: vec3f) -> vec3f {
    return scene.origin + scene.spacing * point;
}

// Trace the air back one step to find the velocity, smoke and heat it brings here.
// Reset the outside air to clear, unheated wind except at shared faces.
@compute @workgroup_size(4, 4, 4)
fn move_gas(@builtin(global_invocation_id) cell: vec3u) {
    let dims = textureDimensions(velocity);
    let moved = gas_move_velocity(velocity, smooth_sampler, cell, scene.spacing, scene.dt);
    let air = select(scene.wind, moved, gas_inner_faces(cell, dims));
    textureStore(velocity_out, cell, vec4f(air, 0.0));

    let from_uv = gas_departure(velocity, smooth_sampler, cell, scene.spacing, scene.dt);
    let carried = textureSampleLevel(gas, smooth_sampler, from_uv, 0.0);
    textureStore(gas_out, cell, select(carried, vec4f(0.0), gas_is_outside(cell, dims)));
}

// Return smoke density and temperature above ambient in kelvin. Replenish both
// at the source, let them fade and keep only the share outside solid objects.
fn smoke_and_heat(cell: vec3u) -> vec2f {
    if gas_is_outside(cell, textureDimensions(gas)) {
        return vec2f(0.0);
    }
    let centre = world(vec3f(cell) + 0.5);
    var content = textureLoad(gas, cell, 0).xy;
    let from_source = distance(centre, scene.source);
    if from_source < scene.source_radius {
        // Vary the heat across the source and over time to break the plume into billows.
        let flicker = gradient_noise_3d(5.0 * centre - vec3f(0.0, 4.0 * scene.time, 0.0), 7u);
        let fresh = vec2f(scene.source_smoke, scene.source_heating * max(1.0 + 1.5 * flicker, 0.0));

        // Taper the supply over two cell widths to soften the outline of the source.
        let edge = saturate(0.5 * (scene.source_radius - from_source) / scene.spacing);
        content = max(content, edge * fresh);
    }
    let open = gas_open(solid_surface(scene, centre).distance, scene.spacing);
    return gas_fade(content, scene.material, scene.dt) * open;
}

// Refresh the smoke and heat, then let buoyancy, swirls and the ball move the air.
@compute @workgroup_size(4, 4, 4)
fn push_gas(@builtin(global_invocation_id) cell: vec3u) {
    // Find how much of each face is open and how fast the solid part moves.
    var solid: vec3f;
    var open: vec3f;
    for (var axis = 0u; axis < 3u; axis++) {
        let face = world(vec3f(cell) + 0.5 - 0.5 * vec3f(step_along(axis)));
        let surface = solid_surface(scene, face);
        solid[axis] = surface.velocity[axis];
        open[axis] = gas_open(surface.distance, scene.spacing);
    }

    // Use the same 16-bit values here that the pressure passes will read back.
    open = quantizeToF16(open);
    textureStore(walls_out, cell, vec4f(open, 0.0));

    // Lift at the bottom face uses the average smoke and heat in the two adjoining
    // cells. At y = 0, use the outside cell twice to stay within the grid.
    let content = smoke_and_heat(cell);
    let below = vec3u(cell.x, max(cell.y, 1u) - 1u, cell.z);
    let across = 0.5 * (content + smoke_and_heat(below));
    var push = swirl_push(spin, cell, scene.spacing, 0.0, scene.material);
    push.y += gas_lift(across.x, across.y, scene.material);

    let inside = gas_inner_faces(cell, textureDimensions(velocity));
    let pushed = select(vec3f(0.0), push, inside) * scene.dt;
    let air = gas_wall(textureLoad(velocity, cell, 0).xyz + pushed, solid, open);
    textureStore(velocity_out, cell, vec4f(air, 0.0));
    textureStore(gas_out, cell, vec4f(content, 0.0, 0.0));
}

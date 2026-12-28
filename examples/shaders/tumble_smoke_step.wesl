//! Advance the smoke by one fixed time step while shapes from the physics engine push the
//! air around. Run `move_gas`, `measure_spin` and `push_gas` in order, then balance the flow.
//! The shared `gas_passes` shader measures rotation and handles the flow correction.
//!
//! Use the same textures and bindings as `smoke_step`, plus the list of shapes.

import gale_gpu::collision::surface::{SurfaceSample_3d, surface_empty_3d, surface_nearest_3d};
import gale_gpu::solvers::gas::{
    GasMaterial, gas_departure, gas_fade, gas_lift, gas_move_velocity, gas_open, gas_wall
};
import nibe_gpu::noise::gradient::gradient_noise_3d;
import package::gas_grid::{is_outer, step_along, swirl_push, touches_inside};
import package::tumble_scene::{clearing, smoke_corner, smoke_spacing};
import package::tumble_solids::nearest_solid;

// Settings for one step. `smokeSettings` in `demo/tumble_effects.js` fills 64 bytes.
struct TumbleSmoke {
    // Air entering the grid, in metres per second along each axis.
    wind: vec3f,
    // Time to advance in seconds.
    dt: f32,
    // Elapsed simulation time in seconds. This controls how the heat varies.
    time: f32,
    // Time in seconds from the end of this step to the end of the frame.
    seconds_ago: f32,
    // How strongly the air rises and swirls and how fast the smoke thins and cools.
    @align(16) material: GasMaterial,
}

@group(0) @binding(0) var<uniform> settings: TumbleSmoke;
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

// Place and size in metres of the round source of smoke.
const smoke_source = vec3f(clearing.x, 0.12, clearing.y);
const source_radius = 0.26;

// Convert a position in cell widths from the grid's corner to world coordinates in metres.
fn world(point: vec3f) -> vec3f {
    return smoke_corner + smoke_spacing * point;
}

// Sample the ground or the nearest shape as it was at the end of this step. A surface more
// than half a cell away leaves a face fully open, so ignore those beyond one cell.
fn solid_at(point: vec3f) -> SurfaceSample_3d {
    let ground = SurfaceSample_3d(point.y, vec3f(0.0, 1.0, 0.0), vec3f(0.0));
    let nearby = surface_nearest_3d(surface_empty_3d(smoke_spacing), ground);
    return nearest_solid(point, settings.seconds_ago, nearby);
}

// Trace the air back one step to find the velocity, smoke and heat it brings here.
// Reset the outside air to clear, unheated wind except at shared faces.
@compute @workgroup_size(4, 4, 4)
fn move_gas(@builtin(global_invocation_id) cell: vec3u) {
    let dims = textureDimensions(velocity);
    let moved = gas_move_velocity(velocity, smooth_sampler, cell, smoke_spacing, settings.dt);
    let air = select(settings.wind, moved, touches_inside(cell, dims));
    textureStore(velocity_out, cell, vec4f(air, 0.0));

    let from_uv = gas_departure(velocity, smooth_sampler, cell, smoke_spacing, settings.dt);
    let carried = textureSampleLevel(gas, smooth_sampler, from_uv, 0.0);
    textureStore(gas_out, cell, select(carried, vec4f(0.0), is_outer(cell, dims)));
}

// Return smoke density and temperature above ambient in kelvin. Replenish both at the
// source, let them fade and keep only the share outside solid objects.
fn smoke_and_heat(cell: vec3u) -> vec2f {
    if is_outer(cell, textureDimensions(gas)) {
        return vec2f(0.0);
    }
    let centre = world(vec3f(cell) + 0.5);
    var content = textureLoad(gas, cell, 0).xy;
    let from_source = distance(centre, smoke_source);
    if from_source < source_radius {
        // Vary the heat across the source and over time to break the plume into billows.
        let flicker = gradient_noise_3d(5.0 * centre - vec3f(0.0, 4.0 * settings.time, 0.0), 7u);
        let fresh = vec2f(1.0, 170.0 * max(1.0 + 1.5 * flicker, 0.0));
        let edge = saturate(0.5 * (source_radius - from_source) / smoke_spacing);
        content = max(content, edge * fresh);
    }
    let open = gas_open(solid_at(centre).distance, smoke_spacing);
    return gas_fade(content, settings.material, settings.dt) * open;
}

// Refresh the smoke and heat, then let buoyancy, swirls and the shapes move the air.
@compute @workgroup_size(4, 4, 4)
fn push_gas(@builtin(global_invocation_id) cell: vec3u) {
    // Find how much of each face is open and how fast the solid part moves.
    var solid: vec3f;
    var open: vec3f;
    for (var axis = 0u; axis < 3u; axis++) {
        let face = world(vec3f(cell) + 0.5 - 0.5 * vec3f(step_along(axis)));
        let surface = solid_at(face);
        solid[axis] = surface.velocity[axis];
        open[axis] = gas_open(surface.distance, smoke_spacing);
    }

    // Use the same 16-bit values here that the pressure passes will read back.
    open = quantizeToF16(open);
    textureStore(walls_out, cell, vec4f(open, 0.0));

    // Lift at the bottom face uses the average smoke and heat in the two adjoining cells.
    let content = smoke_and_heat(cell);
    let below = vec3u(cell.x, max(cell.y, 1u) - 1u, cell.z);
    let across = 0.5 * (content + smoke_and_heat(below));
    var push = swirl_push(spin, cell, smoke_spacing, 0.0, settings.material);
    push.y += gas_lift(across.x, across.y, settings.material);

    let inside = touches_inside(cell, textureDimensions(velocity));
    let pushed = select(vec3f(0.0), push, inside) * settings.dt;
    let air = gas_wall(textureLoad(velocity, cell, 0).xyz + pushed, solid, open);
    textureStore(velocity_out, cell, vec4f(air, 0.0));
    textureStore(gas_out, cell, vec4f(content, 0.0, 0.0));
}

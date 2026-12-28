//! Advance smoke by one fixed step as moving shapes push the air. Run `move_gas`, then
//! `measure_spin` from `gas_passes`, then `push_gas`.
//!
//! Run `measure_outflow` from `gas_passes`, then use `gas_balance` to find the pressure.
//! Finish with `release` from `gas_passes` to adjust the air speeds.
//!
//! Use the textures and bindings from `smoke_step` and bind the shape list as well.

import gale_gpu::collision::surface::{SurfaceSample_3d, surface_empty_3d, surface_nearest_3d};
import gale_gpu::solvers::gas::{
    GasMaterial,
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
import package::tumble_scene::{clearing, smoke_corner, smoke_spacing};
import package::tumble_solids::touching_solid;

// For each step, `smokeSettings` in `demo/tumble_effects.js` writes 64 bytes.
struct TumbleSmoke {
    // Incoming air velocity along each axis in metres per second.
    wind: vec3f,
    // Duration of one step in seconds.
    dt: f32,
    // Elapsed simulation time in seconds. The heat source varies with time.
    time: f32,
    // Seconds remaining in the frame after this step.
    seconds_ago: f32,
    // Controls how the air rises and swirls and how quickly the smoke thins and cools.
    @align(16) material: GasMaterial,
}

@group(0) @binding(0) var<uniform> settings: TumbleSmoke;
@group(0) @binding(1) var smooth_sampler: sampler;
// Signed air speeds in m/s through the three cell faces at the lowest x, y and z.
@group(0) @binding(2) var velocity: texture_3d<f32>;
// Red stores smoke density. Green stores the temperature difference from ambient in kelvin.
@group(0) @binding(3) var gas: texture_3d<f32>;
// `measure_spin` supplies the local rotation and its strength.
@group(0) @binding(4) var spin: texture_3d<f32>;

@group(0) @binding(8) var velocity_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(9) var gas_out: texture_storage_3d<rgba16float, write>;
// Fraction of each low face open to airflow, from 0 for blocked to 1 for fully open.
@group(0) @binding(10) var walls_out: texture_storage_3d<rgba16float, write>;

// Centre and radius of the smoke source in metres.
const smoke_source = vec3f(clearing.x, 0.12, clearing.y);
const source_radius = 0.26;

// Convert a position in cell widths from the grid's corner to world coordinates in metres.
fn world(point: vec3f) -> vec3f {
    return smoke_corner + smoke_spacing * point;
}

// Sample the nearest surface at the end of this step, including the ground. A gap of half a
// cell leaves a face fully open, so a search range of one cell is enough.
fn solid_at(point: vec3f) -> SurfaceSample_3d {
    let ground = SurfaceSample_3d(point.y, vec3f(0.0, 1.0, 0.0), vec3f(0.0));
    let nearby = surface_nearest_3d(surface_empty_3d(smoke_spacing), ground);
    return touching_solid(point, settings.seconds_ago, nearby);
}

// Trace air back one step to find the velocity, smoke and heat it carries. Clear smoke and
// excess heat in outer cells. Use the wind speed on faces that do not touch the interior.
@compute @workgroup_size(4, 4, 4)
fn move_gas(@builtin(global_invocation_id) cell: vec3u) {
    let dims = textureDimensions(velocity);
    let moved = gas_move_velocity(velocity, smooth_sampler, cell, smoke_spacing, settings.dt);
    let air = select(settings.wind, moved, gas_inner_faces(cell, dims));
    textureStore(velocity_out, cell, vec4f(air, 0.0));

    let from_uv = gas_departure(velocity, smooth_sampler, cell, smoke_spacing, settings.dt);
    let carried = textureSampleLevel(gas, smooth_sampler, from_uv, 0.0);
    textureStore(gas_out, cell, select(carried, vec4f(0.0), gas_is_outside(cell, dims)));
}

// Return smoke density and temperature above ambient in kelvin. Add smoke and heat at the
// source, let both fade and reduce them where solids fill the cell.
fn smoke_and_heat(cell: vec3u) -> vec2f {
    if gas_is_outside(cell, textureDimensions(gas)) {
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

// Update smoke and heat, then apply lift, swirling motion and the push from moving shapes.
@compute @workgroup_size(4, 4, 4)
fn push_gas(@builtin(global_invocation_id) cell: vec3u) {
    // Find the open fraction of each face and the velocity of the solid across it.
    var solid: vec3f;
    var open: vec3f;
    for (var axis = 0u; axis < 3u; axis++) {
        let face = world(vec3f(cell) + 0.5 - 0.5 * vec3f(step_along(axis)));
        let surface = solid_at(face);
        solid[axis] = surface.velocity[axis];
        open[axis] = gas_open(surface.distance, smoke_spacing);
    }

    // Round the open fractions to the same 16-bit precision the pressure passes read.
    open = quantizeToF16(open);
    textureStore(walls_out, cell, vec4f(open, 0.0));

    // Average smoke and heat on either side of the bottom face to compute lift there.
    let content = smoke_and_heat(cell);
    let below = vec3u(cell.x, max(cell.y, 1u) - 1u, cell.z);
    let across = 0.5 * (content + smoke_and_heat(below));
    var push = swirl_push(spin, cell, smoke_spacing, 0.0, settings.material);
    push.y += gas_lift(across.x, across.y, settings.material);

    let inside = gas_inner_faces(cell, textureDimensions(velocity));
    let pushed = select(vec3f(0.0), push, inside) * settings.dt;
    let air = gas_wall(textureLoad(velocity, cell, 0).xyz + pushed, solid, open);
    textureStore(velocity_out, cell, vec4f(air, 0.0));
    textureStore(gas_out, cell, vec4f(content, 0.0, 0.0));
}

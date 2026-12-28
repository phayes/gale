//! Advance cannon smoke by one fixed step. Run `place_smoke` and `move_gas`, then
//! `measure_spin` from `gas_passes`, followed by `push_gas`.
//!
//! Run `measure_outflow` from `gas_passes`, then use `gas_balance` to find the pressure.
//! Finish with `release` from `gas_passes` to adjust the air speeds.

import gale_gpu::collision::surface::{SurfaceSample_3d, rigid_point_velocity_3d, surface_nearest_3d};
import gale_gpu::dynamics::rigid_body::RigidState_3d;
import gale_gpu::solvers::gas::{
    gas_departure,
    gas_inner_faces,
    gas_is_outside,
    gas_lift,
    gas_move_velocity,
    gas_open,
    gas_wall
};
import nibe_gpu::transforms::quaternion::{quat_conjugate, quat_rotate};
import package::gas_grid::{step_along, swirl_push};
import package::ship_guns::{PartCopy, broadside_time, first_barrel, gun_count, gun_since_fired};
import package::ship_hull::hull_distance;
import package::ship_smoke::{
    SmokeSettings, SmokeWindow, blast_time, blown_air, burnt_smoke, gun_blast, is_ship_near_edge, is_smoky,
    most_blasts, smoke_cells, smoke_corner, smoke_material, smoke_spacing
};

@group(0) @binding(0) var<uniform> settings: SmokeSettings;
@group(0) @binding(1) var smooth_sampler: sampler;
// RGB stores wind-relative air speeds in m/s through each cell's low x, y and z faces.
@group(0) @binding(2) var velocity: texture_3d<f32>;
// RGBA stores smoke density, temperature above ambient in kelvin, fuel and fraction of oxygen used.
@group(0) @binding(3) var gas: texture_3d<f32>;
// Local rotation and its strength from `measure_spin`.
@group(0) @binding(4) var spin: texture_3d<f32>;
@group(0) @binding(8) var velocity_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(9) var gas_out: texture_storage_3d<rgba16float, write>;
// RGB stores the open fraction of each low face in x, y, z order. Alpha stores the expansion rate
// in cell volumes per second.
@group(0) @binding(10) var walls_out: texture_storage_3d<rgba16float, write>;

// Bind the same buffer as `placed` when running `place_smoke` and as `window` for later reads.
@group(0) @binding(20) var<storage, read> window: SmokeWindow;
@group(0) @binding(21) var<storage, read> hulls: array<RigidState_3d>;
@group(0) @binding(22) var<storage, read_write> placed: SmokeWindow;
@group(0) @binding(23) var<storage, read> copies: array<PartCopy>;
// Clear this flag to 0 before each `find_smoke` pass. A value of 1 means
// at least one cell meets the smoke or heat threshold.
@group(0) @binding(24) var<storage, read_write> smoke_left: atomic<u32>;

// Half the dimensions in metres of a box enclosing the hull in ship coordinates.
const hull_reach = vec3f(8.0, 12.0, 27.0);

fn wind() -> vec3f {
    return vec3f(settings.wind.x, 0.0, settings.wind.y);
}

// Move the grid with the wind and list the active jets. During a broadside, shift the grid
// back towards the ship in whole cells as needed to keep the guns inside.
@compute @workgroup_size(1)
fn place_smoke() {
    let hull = hulls[0];
    placed.origin += settings.dt * wind();
    placed.carried += settings.dt * wind();
    placed.shift = vec3i(0);
    let corner = smoke_corner(hull.pose.position, settings.wind - hull.velocity.xz);
    let is_firing = any(settings.firing_ages < vec2f(broadside_time));
    if settings.is_fresh == 1u {
        // Shift by the full grid size so no cell keeps air from the previous simulation.
        placed.origin = corner;
        placed.shift = vec3i(smoke_cells);
    } else if is_firing && is_ship_near_edge(hull.pose.position, placed.origin) {
        placed.shift = vec3i(round((corner - placed.origin) / smoke_spacing));
        placed.origin += smoke_spacing * vec3f(placed.shift);
    }

    var count = 0u;
    for (var i = 0u; i < gun_count && count < most_blasts; i++) {
        let barrel = copies[first_barrel + i];
        let since = gun_since_fired(i, barrel, settings.firing_ages);
        if since >= 0.0 && since < blast_time {
            placed.blasts[count] = gun_blast(i, barrel, hull, since);
            count++;
        }
    }
    placed.blast_count = count;
}

// Trace the air back one step to find what enters each cell. Newly exposed cells start
// with clean air moving at wind speed.
@compute @workgroup_size(4, 4, 4)
fn move_gas(@builtin(global_invocation_id) cell: vec3u) {
    let dims = textureDimensions(velocity);
    let old = vec3i(cell) + window.shift;
    if any(old < vec3i(0)) || any(old >= vec3i(dims)) {
        textureStore(velocity_out, cell, vec4f(0.0));
        textureStore(gas_out, cell, vec4f(0.0));
        return;
    }
    let source = vec3u(old);
    let moved = gas_move_velocity(velocity, smooth_sampler, source, smoke_spacing, settings.dt);
    let is_inside = gas_inner_faces(cell, dims) & gas_inner_faces(source, dims);
    textureStore(velocity_out, cell, vec4f(select(vec3f(0.0), moved, is_inside), 0.0));

    let from_uv = gas_departure(velocity, smooth_sampler, source, smoke_spacing, settings.dt);
    let carried = textureSampleLevel(gas, smooth_sampler, from_uv, 0.0);
    textureStore(gas_out, cell, select(carried, vec4f(0.0), gas_is_outside(cell, dims)));
}

// Sample the nearer surface of the hull or the flat, stationary sea near the ship.
// Return signed distance in metres and velocity in m/s. Leave the normal at zero.
fn solid_at(position: vec3f) -> SurfaceSample_3d {
    let sea = SurfaceSample_3d(position.y, vec3f(0.0), vec3f(0.0));
    let offset = position - hulls[0].pose.position;
    let place = quat_rotate(quat_conjugate(hulls[0].pose.orientation), offset);

    // Outside the hull's bounding box, only the sea can block the flow.
    if any(abs(place) > hull_reach) {
        return sea;
    }
    let moving = rigid_point_velocity_3d(hulls[0].velocity, hulls[0].spin, offset);
    return surface_nearest_3d(sea, SurfaceSample_3d(hull_distance(place), vec3f(0.0), moving));
}

// Burn the powder and update air velocity for the jets, rising heat, swirls and moving hull.
@compute @workgroup_size(4, 4, 4)
fn push_gas(@builtin(global_invocation_id) cell: vec3u) {
    var solid: vec3f;
    var open: vec3f;
    var blown = textureLoad(velocity, cell, 0).xyz;
    for (var axis = 0u; axis < 3u; axis++) {
        let point = vec3f(cell) + 0.5 - 0.5 * vec3f(step_along(axis));
        let position = window.origin + smoke_spacing * point;
        let surface = solid_at(position);
        open[axis] = gas_open(surface.distance, smoke_spacing);
        solid[axis] = (surface.velocity - wind())[axis];
        blown[axis] = blown_air(&window, blown, position, wind(), settings.time)[axis];
    }

    // Round to 16 bits to match the open fractions the pressure passes read from the texture.
    open = quantizeToF16(open);
    let dims = textureDimensions(velocity);
    let own = burn_cell(cell, dims);
    textureStore(walls_out, cell, vec4f(open, own[1].x));
    textureStore(gas_out, cell, own[0]);

    // Use the average of the cells above and below this face to calculate lift.
    let below = vec3u(cell.x, max(cell.y, 1u) - 1u, cell.z);
    let across = 0.5 * (own[0] + burn_cell(below, dims)[0]);
    var push = swirl_push(spin, cell, smoke_spacing, 0.0, smoke_material);
    push.y += gas_lift(across.x, across.y, smoke_material);

    let pushed = select(vec3f(0.0), push, gas_inner_faces(cell, dims)) * settings.dt;
    textureStore(velocity_out, cell, vec4f(gas_wall(blown + pushed, solid, open), 0.0));
}

// Run once per cell after updating the smoke. Any cell with enough smoke
// or heat sets the shared flag. Other cells leave it alone.
@compute @workgroup_size(4, 4, 4)
fn find_smoke(@builtin(global_invocation_id) cell: vec3u) {
    if is_smoky(textureLoad(gas, cell, 0)) {
        atomicStore(&smoke_left, 1u);
    }
}

// Return the gas after burning in element 0 and the expansion rate in cell volumes per second
// in element 1's x component. Outer cells return zeros.
fn burn_cell(cell: vec3u, dims: vec3u) -> array<vec4f, 2> {
    if gas_is_outside(cell, dims) {
        return array(vec4f(0.0), vec4f(0.0));
    }
    let position = window.origin + smoke_spacing * (vec3f(cell) + 0.5);
    let burnt = burnt_smoke(&window, textureLoad(gas, cell, 0), position, settings.time, settings.dt);
    let open = gas_open(solid_at(position).distance, smoke_spacing);
    return array(open * burnt.gas, vec4f(open * burnt.expansion));
}

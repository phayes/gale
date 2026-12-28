//! Moves the mist around the hull and through the wake for one fixed time step.
//!
//! Run `place_mist` to follow the ship, then `move_gas` to carry mist with the air.
//! Run `measure_spin` before `push_gas` so the swirling air can stir the mist.
//!
//! Finish by balancing the air flowing into and out of each cell. Run `measure_outflow`,
//! solve for pressure with `gas_balance`, then adjust air speeds with `release`.
//! `gas_passes` supplies `measure_spin`, `measure_outflow` and `release`.

import gale_gpu::dynamics::rigid_body::RigidState_3d;
import gale_gpu::effects::mist::mist_refill;
import gale_gpu::solvers::gas::{
    gas_departure,
    gas_inner_faces,
    gas_is_outside,
    gas_lift,
    gas_move_velocity,
    gas_open,
    gas_wall
};
import nibe_gpu::memory::moving_grid::moving_grid_contains_3d;
import nibe_gpu::transforms::quaternion::quat_rotate;
import package::gas_grid::{step_along, swirl_push};
import package::ship_air::{hull_at, solid_at};
import package::ship_guns::PartCopy;
import package::ship_mist::{
    MistSettings, calm_density, layer, mist_cells, mist_corner, mist_material, mist_spacing
};
import package::ship_smoke::{SmokeWindow, blast_share, blown_air, list_blasts};

@group(0) @binding(0) var<uniform> settings: MistSettings;
@group(0) @binding(1) var smooth_sampler: sampler;
// Red, green and blue give air speeds in m/s across the faces at the cell's minimum x, y and z.
@group(0) @binding(2) var velocity: texture_3d<f32>;
// Read mist density from the red channel.
@group(0) @binding(3) var gas: texture_3d<f32>;
// `measure_spin` records the direction and strength of local swirls here.
@group(0) @binding(4) var spin: texture_3d<f32>;
@group(0) @binding(8) var velocity_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(9) var gas_out: texture_storage_3d<rgba16float, write>;
// The RGB channels give the fraction open to air on the matching face in `velocity`.
@group(0) @binding(10) var walls_out: texture_storage_3d<rgba16float, write>;

// `place_mist` writes the grid position and cannon blasts to `placed`.
// Later passes read the same buffer as `window`.
@group(0) @binding(20) var<storage, read> window: SmokeWindow;
@group(0) @binding(21) var<storage, read> hulls: array<RigidState_3d>;
@group(0) @binding(22) var<storage, read_write> placed: SmokeWindow;
@group(0) @binding(23) var<storage, read> copies: array<PartCopy>;

// Only reinforce swirls above this rotation rate per second so still air stays calm.
const weakest_swirl = 0.25;

fn wind() -> vec3f {
    return vec3f(settings.wind.x, 0.0, settings.wind.y);
}

// Position the grid to cover the ship and its wake. Record any active cannon blasts.
@compute @workgroup_size(1)
fn place_mist() {
    let hull = hulls[0];
    let bow = quat_rotate(hull.pose.orientation, vec3f(0.0, 0.0, 1.0)).xz;
    let corner = mist_corner(hull.pose.position, normalize(bow));

    // On a fresh start, shift by a whole grid so no cell inherits an old wake.
    let moved = vec3i(round((corner - placed.origin) / mist_spacing));
    placed.shift = select(moved, vec3i(mist_cells), settings.is_fresh == 1u);
    placed.origin = corner;
    list_blasts(&placed, &copies, hull, settings.firing_ages);
}

fn centre_of(cell: vec3u) -> vec3f {
    return window.origin + mist_spacing * (vec3f(cell) + 0.5);
}

// Trace the air in each cell back to its previous position to find the mist it carries.
// Fill newly exposed cells with the local wind and undisturbed mist.
@compute @workgroup_size(4, 4, 4)
fn move_gas(@builtin(global_invocation_id) cell: vec3u) {
    let dims = textureDimensions(velocity);
    let calm = calm_density(centre_of(cell), settings.drift);
    let old = vec3i(cell) + window.shift;
    if !moving_grid_contains_3d(old, vec3i(0), dims) {
        textureStore(velocity_out, cell, vec4f(wind(), 0.0));
        textureStore(gas_out, cell, vec4f(calm, 0.0, 0.0, 0.0));
        return;
    }
    let source = vec3u(old);
    let moved = gas_move_velocity(velocity, smooth_sampler, source, mist_spacing, settings.dt);
    let is_kept = gas_inner_faces(cell, dims) & gas_inner_faces(source, dims);
    textureStore(velocity_out, cell, vec4f(select(wind(), moved, is_kept), 0.0));

    let from_uv = gas_departure(velocity, smooth_sampler, source, mist_spacing, settings.dt);
    let carried = textureSampleLevel(gas, smooth_sampler, from_uv, 0.0).x;
    textureStore(gas_out, cell, vec4f(select(carried, calm, gas_is_outside(cell, dims)), 0.0, 0.0, 0.0));
}

// Return the updated density in x. The difference from undisturbed mist in y determines
// whether air rises in a cleared patch or sinks where the mist is thicker.
fn settled(cell: vec3u) -> vec2f {
    let point = centre_of(cell);
    let calm = calm_density(point, settings.drift);
    if gas_is_outside(cell, textureDimensions(gas)) {
        return vec2f(calm, 0.0);
    }
    var density = mist_refill(textureLoad(gas, cell, 0).x, calm, layer, settings.dt);

    // The hull displaces mist, and each cannon blast clears some mist near its muzzle.
    density *= gas_open(hull_at(hulls[0], point).distance, mist_spacing);
    for (var i = 0u; i < window.blast_count; i++) {
        density *= 1.0 - blast_share(window.blasts[i], point, settings.time);
    }
    return vec2f(density, density - calm);
}

// Update the mist and air as the hull moves, cannons fire and dense mist sinks into the wake.
@compute @workgroup_size(4, 4, 4)
fn push_gas(@builtin(global_invocation_id) cell: vec3u) {
    var solid: vec3f;
    var open: vec3f;
    var air = textureLoad(velocity, cell, 0).xyz;
    for (var axis = 0u; axis < 3u; axis++) {
        let face = centre_of(cell) - 0.5 * mist_spacing * vec3f(step_along(axis));
        let surface = solid_at(hulls[0], face);
        open[axis] = gas_open(surface.distance, mist_spacing);
        solid[axis] = surface.velocity[axis];
        air[axis] = blown_air(&window, air, face, vec3f(0.0), settings.time)[axis];
    }

    // Round each opening to match the 16-bit value the pressure solver reads.
    open = quantizeToF16(open);
    textureStore(walls_out, cell, vec4f(open, 0.0));

    let own = settled(cell);
    let below = settled(vec3u(cell.x, max(cell.y, 1u) - 1u, cell.z));
    textureStore(gas_out, cell, vec4f(own.x, 0.0, 0.0, 0.0));
    var push = swirl_push(spin, cell, mist_spacing, weakest_swirl, mist_material);
    push.y += gas_lift(0.5 * (own.y + below.y), 0.0, mist_material);

    let inside = gas_inner_faces(cell, textureDimensions(velocity));
    let pushed = select(vec3f(0.0), push, inside) * settings.dt;
    textureStore(velocity_out, cell, vec4f(gas_wall(air + pushed, solid, open), 0.0));
}

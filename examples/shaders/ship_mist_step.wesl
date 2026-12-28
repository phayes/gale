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
    gas_fade,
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
    MistSettings,
    blast_heating,
    blast_swell,
    calm_density,
    drying,
    layer,
    mist_cells,
    mist_corner,
    mist_material,
    mist_spacing
};
import package::ship_smoke::{SmokeWindow, blown_air, list_blasts, strongest_blast};

@group(0) @binding(0) var<uniform> settings: MistSettings;
@group(0) @binding(1) var smooth_sampler: sampler;
// Red, green and blue give air speeds in m/s across the faces at the cell's minimum x, y and z.
@group(0) @binding(2) var velocity: texture_3d<f32>;
// Red stores mist density. Green stores how many kelvin warmer the air is than its surroundings.
@group(0) @binding(3) var gas: texture_3d<f32>;
// `measure_spin` stores the air's local rotation (curl) in RGB and its strength in alpha.
@group(0) @binding(4) var spin: texture_3d<f32>;
@group(0) @binding(8) var velocity_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(9) var gas_out: texture_storage_3d<rgba16float, write>;
// RGB stores the open fraction of each face in `velocity`. Alpha stores the rate at which
// cannon blasts add gas to the cell, in cell volumes per second.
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

// Trace the air back to where it came from to find the mist and heat it carries.
// Start new cells with the local wind, undisturbed mist and no extra heat.
@compute @workgroup_size(4, 4, 4)
fn move_gas(@builtin(global_invocation_id) cell: vec3u) {
    let dims = textureDimensions(velocity);
    let calm = vec4f(calm_density(centre_of(cell), settings.drift), 0.0, 0.0, 0.0);
    let old = vec3i(cell) + window.shift;
    if !moving_grid_contains_3d(old, vec3i(0), dims) {
        textureStore(velocity_out, cell, vec4f(wind(), 0.0));
        textureStore(gas_out, cell, calm);
        return;
    }
    let source = vec3u(old);
    let moved = gas_move_velocity(velocity, smooth_sampler, source, mist_spacing, settings.dt);
    let is_kept = gas_inner_faces(cell, dims) & gas_inner_faces(source, dims);
    textureStore(velocity_out, cell, vec4f(select(wind(), moved, is_kept), 0.0));

    let from_uv = gas_departure(velocity, smooth_sampler, source, mist_spacing, settings.dt);
    let carried = textureSampleLevel(gas, smooth_sampler, from_uv, 0.0);
    textureStore(gas_out, cell, select(carried, calm, gas_is_outside(cell, dims)));
}

// Conditions in one cell after accounting for the hull, cannon blasts and returning mist.
struct Settled {
    // Mist density and temperature rise above the surrounding air in kelvin, in that order.
    gas: vec2f,
    // Local mist density minus undisturbed density. Denser mist sinks into the wake.
    excess: f32,
    // Rate at which the cannons add gas to this cell, in cell volumes per second.
    expansion: f32,
}

// Work out how much mist and heat remain in the cell at the end of this step.
fn settled(cell: vec3u) -> Settled {
    let point = centre_of(cell);
    let calm = calm_density(point, settings.drift);
    if gas_is_outside(cell, textureDimensions(gas)) {
        return Settled(vec2f(calm, 0.0), 0.0, 0.0);
    }
    let old = textureLoad(gas, cell, 0).xy;
    let share = strongest_blast(&window, point, settings.time);
    // Keep any heat left from an earlier shot if it exceeds the current blast's heat.
    let heating = gas_fade(vec2f(0.0, max(old.y, share * blast_heating)), mist_material, settings.dt).y;

    // Mist can fill only the space outside the hull. Expanding gas displaces some of it,
    // and the air keeps drying the mist until it cools.
    let open = gas_open(hull_at(hulls[0], point).distance, mist_spacing);
    let expansion = open * share * blast_swell;
    let kept = open * exp(-(expansion + drying * heating) * settings.dt);
    let density = kept * mist_refill(old.x, calm, layer, settings.dt);
    return Settled(vec2f(density, heating), density - calm, expansion);
}

// Update the mist and air as the hull and cannon blasts push air aside.
// Record the openings and gas expansion so the pressure solver can spread the blast.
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
    let own = settled(cell);
    let below = settled(vec3u(cell.x, max(cell.y, 1u) - 1u, cell.z));
    textureStore(walls_out, cell, vec4f(open, own.expansion));
    textureStore(gas_out, cell, vec4f(own.gas, 0.0, 0.0));
    var push = swirl_push(spin, cell, mist_spacing, weakest_swirl, mist_material);
    push.y += gas_lift(0.5 * (own.excess + below.excess), 0.5 * (own.gas.y + below.gas.y), mist_material);

    let inside = gas_inner_faces(cell, textureDimensions(velocity));
    let pushed = select(vec3f(0.0), push, inside) * settings.dt;
    textureStore(velocity_out, cell, vec4f(gas_wall(air + pushed, solid, open), 0.0));
}

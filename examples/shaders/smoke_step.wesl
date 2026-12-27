//! Advance the smoke by one fixed time step. Run the passes in file order with one
//! invocation per cell. For each pressure sweep, run `relax` twice, first with
//! `parity` 0 and then 1. Finish with a single `release` pass.
//!
//! Start with zeroed textures of the same grid size. Use linear filtering and clamp
//! to edge for the sampler. Alternate between two velocity textures and two gas
//! textures so each pass reads and writes separate copies. Keep the pressure between steps.

import gale_physics::solvers::gas::{
    gas_departure,
    gas_fade,
    gas_lift,
    gas_move_velocity,
    gas_open,
    gas_release,
    gas_swirl,
    gas_velocity,
    gas_wall,
};
import nibe_gpu::diff::stencil::{central_curl_3d, central_gradient_3d, face_divergence_3d, face_gradient_3d};
import nibe_gpu::noise::gradient::gradient_noise_3d;
import nibe_gpu::numerics::poisson::relax_poisson_3d;
import package::smoke_scene::{SmokeStep, solid_surface};

// Update cells whose x, y and z indices have an even sum (0) or an odd sum (1).
override parity: u32 = 0;

// Scale each pressure correction. The demo uses 1.7 to balance the flow in fewer sweeps.
override relaxation = 1.7;

@group(0) @binding(0) var<uniform> scene: SmokeStep;
@group(0) @binding(1) var smooth_sampler: sampler;
// Signed speeds in m/s through the faces at the cell's lowest x, y and z, respectively.
@group(0) @binding(2) var velocity: texture_3d<f32>;
// Red holds smoke density. Green holds the temperature above ambient in kelvin.
@group(0) @binding(3) var gas: texture_3d<f32>;
// The first three channels give the axis and strength of local rotation as a curl
// vector. The fourth holds its length, in inverse seconds.
@group(0) @binding(4) var spin: texture_3d<f32>;
// Fraction of each low face that air can cross, from 0 (blocked) to 1 (open).
@group(0) @binding(5) var walls: texture_3d<f32>;
// Net flow out of the cell in cell volumes per second. Negative means more air enters.
@group(0) @binding(6) var outflow: texture_3d<f32>;
@group(0) @binding(7) var pressure: texture_3d<f32>;

@group(0) @binding(8) var velocity_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(9) var gas_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(10) var walls_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(11) var spin_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(12) var outflow_out: texture_storage_3d<r32float, write>;
@group(0) @binding(13) var pressure_in_place: texture_storage_3d<r32float, read_write>;

// Reserve the first cell and the last two cells along each axis for outside air.
// The extra layer at the high end supplies wind beyond the last shared face.
fn is_outer(cell: vec3u) -> bool {
    return any(cell == vec3u(0)) || any(cell + 2 >= textureDimensions(velocity));
}

// Check each low face separately. A face shared with an inner cell still carries
// simulated flow even when an outer cell stores its velocity.
fn touches_inside(cell: vec3u) -> vec3<bool> {
    let dims = textureDimensions(velocity);
    let within = (cell >= vec3u(1)) & (cell + 2 < dims);
    let along = (cell >= vec3u(1)) & (cell + 1 < dims);
    return along & vec3(within.y && within.z, within.x && within.z, within.x && within.y);
}

// Return a one-cell offset along positive x (0), y (1) or z (2).
fn step_along(axis: u32) -> vec3u {
    return vec3u(vec3(0u, 1u, 2u) == vec3u(axis));
}

// Convert a position in cell widths from the grid origin to world coordinates in metres.
fn world(point: vec3f) -> vec3f {
    return scene.origin + scene.spacing * point;
}

// Trace the air back one step to find the velocity, smoke and heat it brings here.
// Reset the outside air to clear, unheated wind except at shared faces.
@compute @workgroup_size(4, 4, 4)
fn move_gas(@builtin(global_invocation_id) cell: vec3u) {
    let moved = gas_move_velocity(velocity, smooth_sampler, cell, scene.spacing, scene.dt);
    let air = select(scene.wind, moved, touches_inside(cell));
    textureStore(velocity_out, cell, vec4f(air, 0.0));

    let from_uv = gas_departure(velocity, smooth_sampler, cell, scene.spacing, scene.dt);
    let carried = textureSampleLevel(gas, smooth_sampler, from_uv, 0.0);
    textureStore(gas_out, cell, select(carried, vec4f(0.0), is_outer(cell)));
}

// Measure the direction and strength of rotation around each cell centre.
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
        vec3f(scene.spacing),
    );
    textureStore(spin_out, cell, vec4f(curl, length(curl)));
}

// Return the acceleration in m/s² that restores small swirls blurred by the grid.
// Outside air gets no extra push.
fn swirl_at(cell: vec3u) -> vec3f {
    if is_outer(cell) {
        return vec3f(0.0);
    }
    let x = step_along(0);
    let y = step_along(1);
    let z = step_along(2);
    let growth = central_gradient_3d(
        textureLoad(spin, cell - x, 0).w,
        textureLoad(spin, cell + x, 0).w,
        textureLoad(spin, cell - y, 0).w,
        textureLoad(spin, cell + y, 0).w,
        textureLoad(spin, cell - z, 0).w,
        textureLoad(spin, cell + z, 0).w,
        vec3f(scene.spacing),
    );
    return gas_swirl(textureLoad(spin, cell, 0).xyz, growth, scene.spacing, scene.material);
}

// Return smoke density and temperature above ambient in kelvin. Replenish both
// at the source, let them fade and keep only the share outside solid objects.
fn smoke_and_heat(cell: vec3u) -> vec2f {
    if is_outer(cell) {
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

    // Combine the two cells beside a face to estimate the push there. At index zero,
    // reuse the outer cell so the lookup stays inside the grid.
    let below = vec3u(max(vec3i(cell) - 1, vec3i(0)));
    let content = smoke_and_heat(cell);
    let own = swirl_at(cell);
    var push = 0.5 * vec3f(
        own.x + swirl_at(vec3u(below.x, cell.yz)).x,
        own.y + swirl_at(vec3u(cell.x, below.y, cell.z)).y,
        own.z + swirl_at(vec3u(cell.xy, below.z)).z,
    );
    let across = 0.5 * (content + smoke_and_heat(vec3u(cell.x, below.y, cell.z)));
    push.y += gas_lift(across.x, across.y, scene.material);

    let pushed = select(vec3f(0.0), push, touches_inside(cell)) * scene.dt;
    let air = gas_wall(textureLoad(velocity, cell, 0).xyz + pushed, solid, open);
    textureStore(velocity_out, cell, vec4f(air, 0.0));
    textureStore(gas_out, cell, vec4f(content, 0.0, 0.0));
}

// Measure the imbalance between outgoing and incoming air before correcting the flow.
@compute @workgroup_size(4, 4, 4)
fn measure_outflow(@builtin(global_invocation_id) cell: vec3u) {
    if is_outer(cell) {
        return;
    }
    let high = vec3f(
        textureLoad(velocity, cell + step_along(0), 0).x,
        textureLoad(velocity, cell + step_along(1), 0).y,
        textureLoad(velocity, cell + step_along(2), 0).z,
    );
    let net = face_divergence_3d(textureLoad(velocity, cell, 0).xyz, high, vec3f(scene.spacing));
    textureStore(outflow_out, cell, vec4f(net, 0.0, 0.0, 0.0));
}

// Adjust pressure to reduce the imbalance. Only one set of alternating cells changes
// per pass, so each cell can read its neighbours' pressure while updating its own.
@compute @workgroup_size(4, 4, 4)
fn relax(@builtin(global_invocation_id) cell: vec3u) {
    let is_inside = all(cell >= vec3u(1)) && all(cell + 2 < textureDimensions(pressure_in_place));
    if !is_inside || (cell.x + cell.y + cell.z) % 2u != parity {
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
        vec3f(scene.spacing),
        relaxation,
    );
    textureStore(pressure_in_place, cell, vec4f(relaxed, 0.0, 0.0, 0.0));
}

// Correct the air speed across each face using the pressure difference. Only the
// open part of the face responds.
@compute @workgroup_size(4, 4, 4)
fn release(@builtin(global_invocation_id) cell: vec3u) {
    var air = textureLoad(velocity, cell, 0).xyz;
    if any(touches_inside(cell)) {
        let below = vec3u(max(vec3i(cell) - 1, vec3i(0)));
        let low = vec3f(
            textureLoad(pressure, vec3u(below.x, cell.yz), 0).x,
            textureLoad(pressure, vec3u(cell.x, below.y, cell.z), 0).x,
            textureLoad(pressure, vec3u(cell.xy, below.z), 0).x,
        );
        let gradient = face_gradient_3d(textureLoad(pressure, cell, 0).x, low, vec3f(scene.spacing));
        air = gas_release(air, gradient, textureLoad(walls, cell, 0).xyz);
    }
    textureStore(velocity_out, cell, vec4f(air, 0.0));
}

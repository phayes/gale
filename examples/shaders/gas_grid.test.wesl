import demo::gas_grid::{empty_ahead, is_outer, step_along, touches_inside};
import gale_gpu::solvers::gas::{gas_move_velocity, gas_release};
import nibe_gpu::diff::stencil::{face_divergence_3d, face_gradient_3d};
import nibe_gpu::numerics::poisson::relax_poisson_3d;

// Each step uses two textures. `move_air` reads `velocity` and writes to
// `moved_out`. Then `push_and_balance` reads that result through `moved`
// and writes to `velocity_out`, which becomes the next step's `velocity`.
@group(1) @binding(0) var velocity_out: texture_storage_3d<rgba16float, write>;
@group(1) @binding(1) var velocity: texture_3d<f32>;
@group(1) @binding(2) var moved_out: texture_storage_3d<rgba16float, write>;
@group(1) @binding(3) var moved: texture_3d<f32>;
@group(1) @binding(4) var smooth_sampler: sampler;
@group(1) @binding(5) var<storage, read_write> pressure: array<f32>;
// Wind blows from higher to lower coordinates along x (0), y (1) or z (2).
@group(1) @binding(6) var<storage, read> wind_axis: array<u32>;

// The test grid has 8 cells per side. Cells 1 through 5 on each axis form
// the interior. Each cell is 1 metre wide and each step lasts 1 second.
const side = 8u;
const cell_count = 512u;
var<private> air: array<vec3f, cell_count>;

// Find the cell's position in the array. Each row runs along x, each
// layer stacks rows along y, and layers follow one another along z.
fn index(cell: vec3u) -> u32 {
    return cell.x + side * (cell.y + side * cell.z);
}

fn cell_at(i: u32) -> vec3u {
    return vec3u(i % side, (i / side) % side, i / (side * side));
}

// The incoming wind blows at 1 metre per second. Each step adds this
// same velocity to the air on faces that touch the interior.
fn wind() -> vec3f {
    return -vec3f(step_along(wind_axis[0]));
}

// Carry velocity with the moving air for one step. Reset faces entirely
// outside the box to the incoming wind so fresh air enters at a known speed.
fn move_air(@builtin(workgroup_id) cell: vec3u) {
    let carried = gas_move_velocity(velocity, smooth_sampler, cell, 1.0, 1.0);
    let inside = touches_inside(cell, vec3u(side));
    textureStore(moved_out, cell, vec4f(select(wind(), carried, inside), 0.0));
}

// Accelerate the air, then use pressure to bring the flow into each
// interior cell closer to the flow out.
fn push_and_balance() {
    for (var i = 0u; i < cell_count; i++) {
        let inside = touches_inside(cell_at(i), vec3u(side));
        air[i] = textureLoad(moved, cell_at(i), 0).xyz + select(vec3f(0.0), wind(), inside);
    }

    // Subtract the incoming flow from the outgoing flow in each interior cell.
    var outflow: array<f32, cell_count>;
    for (var i = 0u; i < cell_count; i++) {
        let cell = cell_at(i);
        if !is_outer(cell, vec3u(side)) {
            let high = vec3f(
                air[index(cell + step_along(0))].x,
                air[index(cell + step_along(1))].y,
                air[index(cell + step_along(2))].z,
            );
            outflow[i] = face_divergence_3d(air[i], high, vec3f(1.0));
        }
    }

    // Update pressure eight times per interior cell. Each round starts with
    // cells whose coordinates add up to an even number. Cells with an odd
    // sum then use their neighbours' updated pressures.
    for (var pass_index = 0u; pass_index < 16u; pass_index++) {
        for (var i = 0u; i < cell_count; i++) {
            let cell = cell_at(i);
            if !is_outer(cell, vec3u(side)) && (cell.x + cell.y + cell.z) % 2u == pass_index % 2u {
                relax(cell, outflow[i]);
            }
        }
    }

    // Use the pressure difference across each face to adjust the air velocity.
    // Air can pass freely through every face in this test.
    for (var i = 0u; i < cell_count; i++) {
        let cell = cell_at(i);
        if any(touches_inside(cell, vec3u(side))) {
            let low = vec3f(
                pressure[index(cell - step_along(0))],
                pressure[index(cell - step_along(1))],
                pressure[index(cell - step_along(2))],
            );
            let gradient = face_gradient_3d(pressure[i], low, vec3f(1.0));
            air[i] = gas_release(air[i], gradient, vec3f(1.0));
        }
        textureStore(velocity_out, cell, vec4f(air[i], 0.0));
    }
}

// Use the six neighbouring pressures and the cell's net outflow to
// refine its pressure estimate.
fn relax(cell: vec3u, outflow: f32) {
    var low: vec3f;
    var high: vec3f;
    for (var axis = 0u; axis < 3u; axis++) {
        low[axis] = pressure[index(cell - step_along(axis))];
        high[axis] = pressure[index(cell + step_along(axis))];
    }
    let own = pressure[index(cell)];
    pressure[index(cell)] = relax_poisson_3d(own, low, high, vec3f(1.0), vec3f(1.0), outflow, vec3f(1.0), 1.7);
}

// After six steps, the fastest air should exceed twice the incoming wind
// speed. This checks that the push actually accelerated the air.
//
// For the upper limit, the wind enters at 1 m/s at face 7. The push acts
// as far as face 1, so the air can accelerate at 1 m/s² over at most
// 7 - 1 = 6 metres. For constant acceleration, v² = u² + 2as gives
// v = sqrt(1² + 2 × 1 × 6) = sqrt(13) m/s, just under 3.61 m/s.
//
// If the boundary reuses the accelerated air instead of supplying fresh
// wind, air starting at rest can gain 1 m/s on each step and reach 6 m/s.
fn speeds_up_within_limit() -> vec2<bool> {
    var fastest = 0.0;
    for (var i = 0u; i < cell_count; i++) {
        fastest = max(fastest, length(textureLoad(velocity, cell_at(i), 0).xyz));
    }
    return vec2(fastest > 2.0, fastest < 3.61);
}

// Mark gas in one texel of an otherwise empty map.
fn mark_gas() {
    textureStore(velocity_out, vec3u(5, 2, 3), vec4f(1.0));
}

// Measure in texels from the low corner of the map, with texel centres at halves. The first ray
// starts 0.2 of the way from the centre of texel 1 to the centre of texel 2 along x, and 0.4 of the
// way along y. With steps of half a texel along x, it reaches the next centre after
// 0.8 / 0.5 = 1.6 steps. Going back takes 0.2 / 0.5 = 0.4 steps. Moving 0.4 texels per step down y as
// well, it first reaches a centre there, after 0.4 / 0.4 = 1 step.
//
// The other rays start between texels 4 and 5, next to the gas, and between 6 and 7, just past it.
@texture(velocity_out, rgba16float, 8, 8, 8)
@texture_view(velocity, velocity_out)
@sampler(smooth_sampler, linear, clamp_to_edge)
@setup(mark_gas)
@expects(vec4(true))
fn test_jumps_over_empty_space() -> vec4<bool> {
    let start = vec3f(1.7, 2.9, 3.6) / 8.0;
    let ahead = vec3f(0.5, 0.0, 0.0) / 8.0;
    return vec4(
        abs(empty_ahead(velocity, smooth_sampler, start, ahead) - 1.6) < 1e-4,
        abs(empty_ahead(velocity, smooth_sampler, start, -ahead) - 0.4) < 1e-4,
        abs(empty_ahead(velocity, smooth_sampler, start, vec3f(0.5, -0.4, 0.0) / 8.0) - 1.0) < 1e-4,
        empty_ahead(velocity, smooth_sampler, vec3f(4.7, 2.9, 3.6) / 8.0, ahead) == 0.0
            && empty_ahead(velocity, smooth_sampler, vec3f(6.7, 2.9, 3.6) / 8.0, ahead) > 1.0,
    );
}

@texture(velocity_out, rgba16float, 8, 8, 8)
@texture_view(velocity, velocity_out)
@texture(moved_out, rgba16float, 8, 8, 8)
@texture_view(moved, moved_out)
@sampler(smooth_sampler, linear, clamp_to_edge)
@buffer(pressure, 512, 0)
@buffer(wind_axis, array(0u))
@setup(move_air, 8, 8, 8)
@setup(push_and_balance)
@setup(move_air, 8, 8, 8)
@setup(push_and_balance)
@setup(move_air, 8, 8, 8)
@setup(push_and_balance)
@setup(move_air, 8, 8, 8)
@setup(push_and_balance)
@setup(move_air, 8, 8, 8)
@setup(push_and_balance)
@setup(move_air, 8, 8, 8)
@setup(push_and_balance)
@expects(vec2(true))
fn test_air_from_high_x_does_not_run_away() -> vec2<bool> {
    return speeds_up_within_limit();
}

@texture(velocity_out, rgba16float, 8, 8, 8)
@texture_view(velocity, velocity_out)
@texture(moved_out, rgba16float, 8, 8, 8)
@texture_view(moved, moved_out)
@sampler(smooth_sampler, linear, clamp_to_edge)
@buffer(pressure, 512, 0)
@buffer(wind_axis, array(1u))
@setup(move_air, 8, 8, 8)
@setup(push_and_balance)
@setup(move_air, 8, 8, 8)
@setup(push_and_balance)
@setup(move_air, 8, 8, 8)
@setup(push_and_balance)
@setup(move_air, 8, 8, 8)
@setup(push_and_balance)
@setup(move_air, 8, 8, 8)
@setup(push_and_balance)
@setup(move_air, 8, 8, 8)
@setup(push_and_balance)
@expects(vec2(true))
fn test_air_from_high_y_does_not_run_away() -> vec2<bool> {
    return speeds_up_within_limit();
}

@texture(velocity_out, rgba16float, 8, 8, 8)
@texture_view(velocity, velocity_out)
@texture(moved_out, rgba16float, 8, 8, 8)
@texture_view(moved, moved_out)
@sampler(smooth_sampler, linear, clamp_to_edge)
@buffer(pressure, 512, 0)
@buffer(wind_axis, array(2u))
@setup(move_air, 8, 8, 8)
@setup(push_and_balance)
@setup(move_air, 8, 8, 8)
@setup(push_and_balance)
@setup(move_air, 8, 8, 8)
@setup(push_and_balance)
@setup(move_air, 8, 8, 8)
@setup(push_and_balance)
@setup(move_air, 8, 8, 8)
@setup(push_and_balance)
@setup(move_air, 8, 8, 8)
@setup(push_and_balance)
@expects(vec2(true))
fn test_air_from_high_z_does_not_run_away() -> vec2<bool> {
    return speeds_up_within_limit();
}

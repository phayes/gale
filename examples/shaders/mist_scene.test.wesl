import demo::gas_grid::touches_inside;
import demo::mist_scene::{MistStep, move_cell, normal_density, settle_cell, settling_lift, sharpen_cell, sharpen_density};
import gale_physics::effects::mist::MistLayer;
import gale_physics::solvers::gas::GasMaterial;

@group(1) @binding(0) var velocity_out: texture_storage_3d<rgba16float, write>;
@group(1) @binding(1) var velocity: texture_3d<f32>;
@group(1) @binding(2) var mist_out: texture_storage_3d<rgba16float, write>;
@group(1) @binding(3) var mist: texture_3d<f32>;
@group(1) @binding(4) var smooth_sampler: sampler;
@group(1) @binding(5) var moved_out: texture_storage_3d<rgba16float, write>;
@group(1) @binding(6) var moved: texture_3d<f32>;
@group(1) @binding(7) var sharp_out: texture_storage_3d<rgba16float, write>;
@group(1) @binding(8) var sharp: texture_3d<f32>;

// On each axis of the 8 × 8 × 8 grid, indices 1 through 5 lie inside the simulation.
const side = 8u;

// Disable the walker and recovery. Use a 2 m layer with mean ground density 1. Each unit
// of excess density adds 0.5 m/s² of downward acceleration.
fn step_with(corner: vec3i, shift: vec3i, spacing: f32, dt: f32, wind: vec3f, patchiness: f32) -> MistStep {
    let material = GasMaterial(290.0, 9.8, 0.5, 0.0, 0.0, 0.0, 0.0);
    let layer = MistLayer(1.0, 2.0, patchiness, 3.0, 0.0);
    return MistStep(corner, dt, shift, spacing, wind, 0.0, vec3f(0.0), 1.0, vec3f(0.0), vec2f(0.0), material, layer);
}

// Move all air at 1 m/s along x. Make cell (5, 4, 4) stand out with density 9 against a
// background of 2.
fn mark(@builtin(workgroup_id) cell: vec3u) {
    textureStore(velocity_out, cell, vec4f(1.0, 0.0, 0.0, 0.0));
    textureStore(mist_out, cell, vec4f(select(2.0, 9.0, all(cell == vec3u(5, 4, 4)))));
}

// At 1 m/s the mark travels 0.5 m in 0.5 s, one cell along x. Subtract the grid shift to
// get (6, 4, 4) - (4, -1, 1) = (2, 5, 3). The next cell should still have density 2.
//
// Adding the shift to (5, 3, 3) gives (9, 2, 4), outside the previous grid. Expect fresh
// wind at 3 m/s. The grid starts at y = -100 × 0.5 = -50 m, so this cell is below ground
// and gets the uniform ground density of 1.
@texture(velocity_out, rgba16float, 8, 8, 8)
@texture_view(velocity, velocity_out)
@texture(mist_out, rgba16float, 8, 8, 8)
@texture_view(mist, mist_out)
@sampler(smooth_sampler, linear, clamp_to_edge)
@setup(mark, 8, 8, 8)
@expects(vec3(true))
fn test_mist_keeps_its_place_as_the_grid_moves() -> vec3<bool> {
    let step = step_with(vec3i(0, -100, 0), vec3i(4, -1, 1), 0.5, 0.5, vec3f(3.0, 0.0, 0.0), 0.0);
    let marked = move_cell(step, velocity, mist, smooth_sampler, vec3u(2, 5, 3));
    let after = move_cell(step, velocity, mist, smooth_sampler, vec3u(3, 5, 3));
    let fresh = move_cell(step, velocity, mist, smooth_sampler, vec3u(5, 3, 3));
    return vec3(
        abs(marked.density - 9.0) < 0.05 && all(abs(marked.air - vec3f(1.0, 0.0, 0.0)) < vec3f(0.001)),
        abs(after.density - 2.0) < 0.05,
        fresh.density == 1.0 && all(fresh.air == vec3f(3.0, 0.0, 0.0)),
    );
}

// Add the corner (0, -1, 0) and half a cell to (3, 4, 2), then multiply by 0.5 m to get
// (1.75, 1.75, 1.25) m. Ground height is 0.22 × sin(0.9025) × cos(0.2375) + 0.1 ×
// sin(0.255) ≈ 0.19305 m. That leaves 1.55695 m above ground and density exp(-(1.55695 /
// 2)²) ≈ 0.545516.
@expects(true)
fn test_undisturbed_mist_follows_the_ground() -> bool {
    let step = step_with(vec3i(0, -1, 0), vec3i(0), 0.5, 0.5, vec3f(0.0), 0.0);
    return abs(normal_density(step, vec3u(3, 4, 2)) - 0.545516) < 1e-4;
}

fn patchy_step() -> MistStep {
    return step_with(vec3i(0, -1, 0), vec3i(0), 0.5, 0.5, vec3f(0.0), 1.0);
}

fn fill_with_patches(@builtin(workgroup_id) cell: vec3u) {
    textureStore(mist_out, cell, vec4f(normal_density(patchy_step(), cell)));
}

// Even a dense patch should stay still at its normal density. Allow about 0.001 in
// density for 16-bit storage, or 0.5 × 0.001 = 0.0005 m/s² in lift. Using the full
// density would give about 0.5 m/s² downwards at density 1.
@texture(mist_out, rgba16float, 8, 8, 8)
@texture_view(mist, mist_out)
@setup(fill_with_patches, 8, 8, 8)
@expects(vec2(true))
fn test_undisturbed_mist_stays_still() -> vec2<bool> {
    var strongest = 0.0;
    var thickest = 0.0;
    for (var i = 0u; i < side * side * (side - 1); i++) {
        let below = vec3u(i % side, i / (side * side), (i / side) % side);
        let own = settle_cell(patchy_step(), mist, below + vec3u(0, 1, 0));
        let lift = settling_lift(patchy_step(), own, settle_cell(patchy_step(), mist, below));
        strongest = max(strongest, abs(lift));
        thickest = max(thickest, own.x);
    }
    return vec2((strongest < 0.0006), (thickest > 0.5));
}

fn clear_all(@builtin(workgroup_id) cell: vec3u) {
    textureStore(mist_out, cell, vec4f(0.0));
}

// Clear cells (3, 4, 2) and (3, 3, 2). Their normal densities are about 0.545516 and
// exp(-(1.05695 / 2)²) ≈ 0.756324. The average deficit is 0.65092, so the air should
// rise with acceleration 0.5 × 0.65092 = 0.32546 m/s².
@texture(mist_out, rgba16float, 8, 8, 8)
@texture_view(mist, mist_out)
@setup(clear_all, 8, 8, 8)
@expects(true)
fn test_mist_pushes_clear_air_up() -> bool {
    let step = step_with(vec3i(0, -1, 0), vec3i(0), 0.5, 0.5, vec3f(0.0), 0.0);
    let lift = settling_lift(step, settle_cell(step, mist, vec3u(3, 4, 2)), settle_cell(step, mist, vec3u(3, 3, 2)));
    return abs(lift - 0.32546) < 1e-4;
}

// Move the grid with the wind at 1 m/s along negative x, one 1 m cell per second.
fn windward_step() -> MistStep {
    return step_with(vec3i(0, -100, 0), vec3i(-1, 0, 0), 1.0, 1.0, vec3f(-1.0, 0.0, 0.0), 0.0);
}

fn move_all(@builtin(workgroup_id) cell: vec3u) {
    let carried = move_cell(windward_step(), velocity, mist, smooth_sampler, cell);
    textureStore(moved_out, cell, vec4f(carried.air, 0.0));
}

// Add 1 m/s in the wind direction at every face bordering an inner cell.
fn push_all(@builtin(workgroup_id) cell: vec3u) {
    let push = select(vec3f(0.0), vec3f(-1.0, 0.0, 0.0), touches_inside(cell, vec3u(side)));
    textureStore(velocity_out, cell, vec4f(textureLoad(moved, cell, 0).xyz + push, 0.0));
}

// Save the sharpened air speeds so `push_sharp` can apply the next push.
fn sharpen_all(@builtin(workgroup_id) cell: vec3u) {
    let air = sharpen_cell(windward_step(), velocity, moved, smooth_sampler, cell);
    textureStore(sharp_out, cell, vec4f(air, 0.0));
}

fn push_sharp(@builtin(workgroup_id) cell: vec3u) {
    let push = select(vec3f(0.0), vec3f(-1.0, 0.0, 0.0), touches_inside(cell, vec3u(side)));
    textureStore(velocity_out, cell, vec4f(textureLoad(sharp, cell, 0).xyz + push, 0.0));
}

// Keep the grid fixed. For each cell along x, `mark_ramp` increases the speed
// along z by 1 m/s and the mist density by 1. The outside wind blows only along x.
fn ramp_step() -> MistStep {
    return step_with(vec3i(0, -100, 0), vec3i(0), 1.0, 0.25, vec3f(1.0, 0.0, 0.0), 0.0);
}

fn mark_ramp(@builtin(workgroup_id) cell: vec3u) {
    textureStore(velocity_out, cell, vec4f(1.0, 0.0, f32(cell.x), 0.0));
    textureStore(mist_out, cell, vec4f(f32(cell.x)));
}

fn move_ramp(@builtin(workgroup_id) cell: vec3u) {
    let carried = move_cell(ramp_step(), velocity, mist, smooth_sampler, cell);
    textureStore(moved_out, cell, vec4f(carried.air, 0.0));
}

// The air moves 1 m/s × 0.25 s = 0.25 m, a quarter of a cell along x.
// The z speed rises evenly, so blending gives x - 0.25 m/s at index x.
// Moving back recovers the original speed, leaving nothing to sharpen.
// At x = 5 the expected speed is 4.75 m/s. Including the outside wind's
// zero z speed in the return trip would push the result up to 5 m/s.
@texture(velocity_out, rgba16float, 8, 8, 8)
@texture_view(velocity, velocity_out)
@texture(mist_out, rgba16float, 8, 8, 8)
@texture_view(mist, mist_out)
@texture(moved_out, rgba16float, 8, 8, 8)
@texture_view(moved, moved_out)
@sampler(smooth_sampler, linear, clamp_to_edge)
@setup(mark_ramp, 8, 8, 8)
@setup(move_ramp, 8, 8, 8)
@expects(vec4(true))
fn test_sharpening_ignores_the_wind_outside() -> vec4<bool> {
    var after: vec4f;
    for (var i = 0u; i < 4u; i++) {
        after[i] = sharpen_cell(ramp_step(), velocity, moved, smooth_sampler, vec3u(i + 2, 3, 3)).z;
    }
    return abs(after - vec4f(1.75, 2.75, 3.75, 4.75)) < vec4f(0.01);
}

fn move_ramp_mist(@builtin(workgroup_id) cell: vec3u) {
    let carried = move_cell(ramp_step(), velocity, mist, smooth_sampler, cell);
    textureStore(moved_out, cell, vec4f(carried.density));
}

// The density rises evenly like the z speed above, so index x should hold
// x - 0.25. Fresh mist outside the grid has a density of 2. Including it in the
// return trip would push the result at x = 5 from 4.75 up to 5.
@texture(velocity_out, rgba16float, 8, 8, 8)
@texture_view(velocity, velocity_out)
@texture(mist_out, rgba16float, 8, 8, 8)
@texture_view(mist, mist_out)
@texture(moved_out, rgba16float, 8, 8, 8)
@texture_view(moved, moved_out)
@sampler(smooth_sampler, linear, clamp_to_edge)
@setup(mark_ramp, 8, 8, 8)
@setup(move_ramp_mist, 8, 8, 8)
@expects(vec4(true))
fn test_sharpening_ignores_fresh_mist() -> vec4<bool> {
    var after: vec4f;
    for (var i = 0u; i < 4u; i++) {
        after[i] = sharpen_density(ramp_step(), velocity, mist, moved, smooth_sampler, vec3u(i + 2, 3, 3));
    }
    return abs(after - vec4f(1.75, 2.75, 3.75, 4.75)) < vec4f(0.01);
}

// Sharpen after each move. Whole-cell moves cause little blur, so use the
// same limits as `test_air_does_not_run_away_as_the_grid_moves`. Over 6 m at
// 1 m/s², air gains about sqrt(2 × 1 × 6) = 3.464 m/s relative to the grid.
// Add the grid's 1 m/s and round up to 4.47 m/s. The lower limit of 2.5 m/s
// checks that the repeated pushes actually accelerated the air.
@texture(velocity_out, rgba16float, 8, 8, 8)
@texture_view(velocity, velocity_out)
@texture(mist_out, rgba16float, 8, 8, 8)
@texture_view(mist, mist_out)
@texture(moved_out, rgba16float, 8, 8, 8)
@texture_view(moved, moved_out)
@texture(sharp_out, rgba16float, 8, 8, 8)
@texture_view(sharp, sharp_out)
@sampler(smooth_sampler, linear, clamp_to_edge)
@setup(move_all, 8, 8, 8)
@setup(sharpen_all, 8, 8, 8)
@setup(push_sharp, 8, 8, 8)
@setup(move_all, 8, 8, 8)
@setup(sharpen_all, 8, 8, 8)
@setup(push_sharp, 8, 8, 8)
@setup(move_all, 8, 8, 8)
@setup(sharpen_all, 8, 8, 8)
@setup(push_sharp, 8, 8, 8)
@setup(move_all, 8, 8, 8)
@setup(sharpen_all, 8, 8, 8)
@setup(push_sharp, 8, 8, 8)
@setup(move_all, 8, 8, 8)
@setup(sharpen_all, 8, 8, 8)
@setup(push_sharp, 8, 8, 8)
@setup(move_all, 8, 8, 8)
@setup(sharpen_all, 8, 8, 8)
@setup(push_sharp, 8, 8, 8)
@setup(move_all, 8, 8, 8)
@setup(sharpen_all, 8, 8, 8)
@setup(push_sharp, 8, 8, 8)
@setup(move_all, 8, 8, 8)
@setup(sharpen_all, 8, 8, 8)
@setup(push_sharp, 8, 8, 8)
@expects(vec2(true))
fn test_sharpened_air_does_not_run_away() -> vec2<bool> {
    var fastest = 0.0;
    for (var i = 0u; i < side * side * side; i++) {
        let cell = vec3u(i % side, (i / side) % side, i / (side * side));
        fastest = max(fastest, length(textureLoad(velocity, cell, 0).xyz));
    }
    return vec2((fastest > 2.5), (fastest < 4.47));
}

// The grid shifts one cell along x while the air travels a quarter cell
// in the same direction. Only the slice at x = 3 initially moves sideways
// along z, at 1 m/s.
fn sideways_step() -> MistStep {
    return step_with(vec3i(0, -100, 0), vec3i(1, 0, 0), 1.0, 0.25, vec3f(1.0, 0.0, 0.0), 0.0);
}

fn mark_sideways(@builtin(workgroup_id) cell: vec3u) {
    textureStore(velocity_out, cell, vec4f(1.0, 0.0, select(0.0, 1.0, cell.x == 3u), 0.0));
    textureStore(mist_out, cell, vec4f(select(2.0, 9.0, cell.x == 3u)));
}

fn move_sideways(@builtin(workgroup_id) cell: vec3u) {
    let carried = move_cell(sideways_step(), velocity, mist, smooth_sampler, cell);
    textureStore(moved_out, cell, vec4f(carried.air, 0.0));
}

fn move_sideways_mist(@builtin(workgroup_id) cell: vec3u) {
    let carried = move_cell(sideways_step(), velocity, mist, smooth_sampler, cell);
    textureStore(moved_out, cell, vec4f(carried.density));
}

// At x = 3 the density exceeds the background by 9 - 2 = 7. This excess
// moves like the unit speed in `test_sharpening_undoes_the_blur_of_a_move`.
// After the grid shifts, indices 1 through 4 have densities
// 2 + 7 × (0, 0.9375, 0.15625, 0) = (2, 8.5625, 3.09375, 2).
@texture(velocity_out, rgba16float, 8, 8, 8)
@texture_view(velocity, velocity_out)
@texture(mist_out, rgba16float, 8, 8, 8)
@texture_view(mist, mist_out)
@texture(moved_out, rgba16float, 8, 8, 8)
@texture_view(moved, moved_out)
@sampler(smooth_sampler, linear, clamp_to_edge)
@setup(mark_sideways, 8, 8, 8)
@setup(move_sideways_mist, 8, 8, 8)
@expects(vec4(true))
fn test_sharpening_undoes_the_blur_of_moved_mist() -> vec4<bool> {
    var after: vec4f;
    for (var i = 0u; i < 4u; i++) {
        after[i] = sharpen_density(sideways_step(), velocity, mist, moved, smooth_sampler, vec3u(i + 1, 3, 3));
    }
    return abs(after - vec4f(2.0, 8.5625, 3.09375, 2.0)) < vec4f(0.03);
}

// Use the old grid's x indices first. A quarter-cell move carries 0.25 of
// the sideways speed from x = 3 to x = 4. Indices 2 through 5 now hold
// (0, 0.75, 0.25, 0) m/s. Moving back blends these speeds a second time.
// Add half the difference between the original and returned speeds.
//
// - At x = 3 the return gives 0.75 × 0.75 + 0.25 × 0.25 = 0.625.
//   The corrected speed is 0.75 + (1 - 0.625) / 2 = 0.9375.
// - At x = 4 the return gives 0.75 × 0.25 = 0.1875.
//   The corrected speed is 0.25 - 0.1875 / 2 = 0.15625.
// - At x = 2 the return gives 0.25 × 0.75 = 0.1875. Subtracting half
//   would give -0.09375. Both original neighbours had zero speed, so
//   the correction stops at zero.
//
// Clamping raises the sum from 1 to 1.09375 m/s. The grid shifts one cell
// along x, so the test reads these speeds at indices 1 through 4.
@texture(velocity_out, rgba16float, 8, 8, 8)
@texture_view(velocity, velocity_out)
@texture(mist_out, rgba16float, 8, 8, 8)
@texture_view(mist, mist_out)
@texture(moved_out, rgba16float, 8, 8, 8)
@texture_view(moved, moved_out)
@sampler(smooth_sampler, linear, clamp_to_edge)
@setup(mark_sideways, 8, 8, 8)
@setup(move_sideways, 8, 8, 8)
@expects(vec4(true))
fn test_sharpening_undoes_the_blur_of_a_move() -> vec4<bool> {
    var after: vec4f;
    for (var i = 0u; i < 4u; i++) {
        let air = sharpen_cell(sideways_step(), velocity, moved, smooth_sampler, vec3u(i + 1, 3, 3));
        after[i] = air.z;
    }
    return abs(after - vec4f(0.0, 0.9375, 0.15625, 0.0)) < vec4f(0.005);
}

// The grid travels with the wind, so incoming air starts at rest relative to it. From
// face 7 to face 1 the distance is 6 m. At a steady 1 m/s², the speed gained over 6 m
// would be sqrt(2 × 1 × 6) ≈ 3.464 m/s. Adding the grid speed gives about 4.464 m/s over
// ground, rounded up to 4.47 for the test.
//
// Reusing accelerated air at the edge could add 1 m/s on each of eight steps, reaching 8
// m/s from rest. Require a speed above 2.5 m/s as well to catch a missing push.
@texture(velocity_out, rgba16float, 8, 8, 8)
@texture_view(velocity, velocity_out)
@texture(mist_out, rgba16float, 8, 8, 8)
@texture_view(mist, mist_out)
@texture(moved_out, rgba16float, 8, 8, 8)
@texture_view(moved, moved_out)
@sampler(smooth_sampler, linear, clamp_to_edge)
@setup(move_all, 8, 8, 8)
@setup(push_all, 8, 8, 8)
@setup(move_all, 8, 8, 8)
@setup(push_all, 8, 8, 8)
@setup(move_all, 8, 8, 8)
@setup(push_all, 8, 8, 8)
@setup(move_all, 8, 8, 8)
@setup(push_all, 8, 8, 8)
@setup(move_all, 8, 8, 8)
@setup(push_all, 8, 8, 8)
@setup(move_all, 8, 8, 8)
@setup(push_all, 8, 8, 8)
@setup(move_all, 8, 8, 8)
@setup(push_all, 8, 8, 8)
@setup(move_all, 8, 8, 8)
@setup(push_all, 8, 8, 8)
@expects(vec2(true))
fn test_air_does_not_run_away_as_the_grid_moves() -> vec2<bool> {
    var fastest = 0.0;
    for (var i = 0u; i < side * side * side; i++) {
        let cell = vec3u(i % side, (i / side) % side, i / (side * side));
        fastest = max(fastest, length(textureLoad(velocity, cell, 0).xyz));
    }
    return vec2((fastest > 2.5), (fastest < 4.47));
}

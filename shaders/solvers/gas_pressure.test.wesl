// The gather tests run their checks only with 64 invocations per workgroup. The other tests
// require 256. At any other size the test returns true without checking the result.
//
// Keep 3 words of shared memory in use while the solver runs. Give it exactly the space it
// needs after those words, or one word less to test what happens when it runs out.

import gale_gpu::solvers::gas_pressure::{
    GasPressureCells,
    GasPressureSettings,
    gas_pressure_correct,
    gas_pressure_gather,
    gas_pressure_relax,
    gas_pressure_relax_coarse
};
import workgroup::arena::{Allocation, allocation_ok};
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::scratch::{SCRATCH_SIZE, scratch, scratch_acquire, scratch_release, scratch_try_acquire};

@group(1) @binding(0) var walls_out: texture_storage_3d<rgba16float, write>;
@group(1) @binding(1) var walls: texture_3d<f32>;
@group(1) @binding(2) var outflow_out: texture_storage_3d<r32float, write>;
@group(1) @binding(3) var outflow: texture_3d<f32>;
@group(1) @binding(4) var first_out: texture_storage_3d<r32float, write>;
@group(1) @binding(5) var first: texture_3d<f32>;
@group(1) @binding(6) var second_out: texture_storage_3d<r32float, write>;
@group(1) @binding(7) var second: texture_3d<f32>;
// Results of `gather`, or the coarse pressure that `correct` adds.
@group(1) @binding(8) var coarse_out: texture_storage_3d<rgba32float, write>;
@group(1) @binding(9) var coarse: texture_3d<f32>;

// With a spacing of 2 and a relaxation of 1, one update of a cell with six open faces gives the
// mean of its neighbours minus `outflow * 2 * 2 / 6`.
const spacing = 2.0;

fn is_near(a: f32, b: f32) -> bool {
    return abs(a - b) < 1e-5;
}

fn open_all(@builtin(workgroup_id) cell: vec3u) {
    textureStore(walls_out, cell, vec4f(1.0, 1.0, 1.0, 0.0));
}

fn load_first(x: i32, y: i32, z: i32) -> f32 {
    return textureLoad(first, vec3i(x, y, z), 0).x;
}

fn load_second(x: i32, y: i32, z: i32) -> f32 {
    return textureLoad(second, vec3i(x, y, z), 0).x;
}

const held_count = 3u;
const marker = 0xc0ffeeu;

// Mark the caller's first three words so we can detect an accidental overwrite.
fn hold_words(ctx: WorkgroupContext) -> Allocation {
    let held = scratch_acquire(held_count, ctx);
    if ctx.index < held_count {
        scratch[held.first + ctx.index] = marker;
    }
    workgroupBarrier();
    return held;
}

// Check that the solver preserved the markers and freed all the space it borrowed.
// Release the caller's words too. A failed check prevents the test from storing the result.
fn left_memory_alone(held: Allocation, ctx: WorkgroupContext) -> bool {
    let others = scratch_try_acquire(SCRATCH_SIZE - held_count, ctx);
    _ = scratch_release(others, ctx);
    var is_untouched = true;
    for (var i = 0u; i < held_count; i++) {
        is_untouched &= scratch[held.first + i] == marker;
    }
    _ = scratch_release(held, ctx);
    return allocation_ok(others) && is_untouched;
}

fn store_first(updated: GasPressureCells, held: Allocation, ctx: WorkgroupContext) {
    let is_valid = left_memory_alone(held, ctx);
    for (var i = 0; i < 2; i++) {
        if is_valid && updated.in_grid[i] {
            textureStore(first_out, updated.first + vec3i(0, 0, i), vec4f(updated.pressure[i]));
        }
    }
}

fn store_second(updated: GasPressureCells, held: Allocation, ctx: WorkgroupContext) {
    let is_valid = left_memory_alone(held, ctx);
    for (var i = 0; i < 2; i++) {
        if is_valid && updated.in_grid[i] {
            textureStore(second_out, updated.first + vec3i(0, 0, i), vec4f(updated.pressure[i]));
        }
    }
}

// Start the unshifted pass with zero pressure from `second`.
fn relax_once(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    if WORKGROUP_SIZE == 256u {
        let held = hold_words(ctx);
        store_first(gas_pressure_relax(walls, outflow, second, GasPressureSettings(spacing, 0u, 1u, 1.0), group, ctx), held, ctx);
    }
}

// Update every cell once more, with blocks moved by half their width.
fn relax_shifted(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    if WORKGROUP_SIZE == 256u {
        let held = hold_words(ctx);
        store_second(gas_pressure_relax(walls, outflow, first, GasPressureSettings(spacing, 4u, 1u, 1.0), group, ctx), held, ctx);
    }
}

// Let air pile up in one cell, just behind the edge between two blocks at x = 8.
fn fill_edge(@builtin(workgroup_id) cell: vec3u) {
    textureStore(outflow_out, cell, vec4f(select(0.0, -6.0, all(cell == vec3u(8u, 6u, 6u)))));
}

// The source at x = 8 updates first because its coordinates sum to an even number. Its pressure
// reaches 6 * 4 / 6 = 4. Five neighbours see that change and reach 4 / 6 = 2/3. The cell at x = 7
// reads the previous pressure across the block boundary and stays at zero.
//
// Shifting the blocks puts x = 7 and x = 8 together. The source now reaches 4 + 5/9 = 41/9. Four
// other neighbours of x = 7 each reach (2/3) / 6 = 1/9, while x = 6 stays at zero. Averaging all
// six gives (41/9 + 4/9) / 6 = 5/6 at x = 7.
@texture(walls_out, rgba16float, 16, 16, 16)
@texture_view(walls, walls_out)
@texture(outflow_out, r32float, 16, 16, 16)
@texture_view(outflow, outflow_out)
@texture(first_out, r32float, 16, 16, 16)
@texture_view(first, first_out)
@texture(second_out, r32float, 16, 16, 16)
@texture_view(second, second_out)
@setup(open_all, 16, 16, 16)
@setup(fill_edge, 16, 16, 16)
@setup(relax_once, 2, 2, 2)
@setup(relax_shifted, 3, 3, 3)
@pipeline_override(SCRATCH_SIZE, 1003u)
@expects(vec4(true))
fn test_gas_pressure_crosses_blocks_when_shifted(ctx: WorkgroupContext) -> vec4<bool> {
    if WORKGROUP_SIZE != 256u {
        return vec4(true);
    }
    return vec4(
        is_near(load_first(8, 6, 6), 4.0) && is_near(load_first(7, 6, 6), 0.0),
        is_near(load_first(9, 6, 6), 2.0 / 3.0)
            && is_near(load_first(8, 5, 6), 2.0 / 3.0)
            && is_near(load_first(8, 6, 7), 2.0 / 3.0),
        is_near(load_second(8, 6, 6), 41.0 / 9.0),
        is_near(load_second(7, 6, 6), 5.0 / 6.0),
    );
}

// Close the faces at x = 5 and x = 10 in one row, and all faces of the cell at (10, 10, 10).
fn close_some(@builtin(workgroup_id) cell: vec3u) {
    var open = vec3f(1.0);
    if all(cell == vec3u(5u, 4u, 4u)) || all(cell == vec3u(10u, 4u, 4u)) {
        open.x = 0.0;
    }
    let around = vec3i(cell) - 10;
    open = select(open, vec3f(0.0), vec3(all(around == vec3i(0))));
    for (var axis = 0; axis < 3; axis++) {
        if all(around == vec3i(vec3(0, 1, 2) == vec3i(axis))) {
            open[axis] = 0.0;
        }
    }
    textureStore(walls_out, cell, vec4f(open, 0.0));
}

fn fill_walled(@builtin(workgroup_id) cell: vec3u) {
    let is_source = all(cell == vec3u(4u, 4u, 4u))
        || all(cell == vec3u(10u, 4u, 4u))
        || all(cell == vec3u(10u, 10u, 10u))
        || all(cell == vec3u(13u, 6u, 5u))
        || all(cell == vec3u(14u, 6u, 6u));
    textureStore(outflow_out, cell, vec4f(select(0.0, -6.0, is_source)));
}

// With five open faces, the source at x = 4 reaches 6 * 4 / 5 = 4.8. Nothing passes the closed
// face, and the neighbour at x = 3 gets 4.8 / 6 = 0.8. The source at x = 10 has its closed face on
// the low side, so nothing reaches x = 9. A cell without openings stays at zero.
//
// Outside air starts at x = 14. Its pressure must stay zero even next to a source or in a cell with
// its own outflow.
@texture(walls_out, rgba16float, 16, 16, 16)
@texture_view(walls, walls_out)
@texture(outflow_out, r32float, 16, 16, 16)
@texture_view(outflow, outflow_out)
@texture(first_out, r32float, 16, 16, 16)
@texture_view(first, first_out)
@texture(second_out, r32float, 16, 16, 16)
@texture_view(second, second_out)
@setup(close_some, 16, 16, 16)
@setup(fill_walled, 16, 16, 16)
@setup(relax_once, 2, 2, 2)
@pipeline_override(SCRATCH_SIZE, 1003u)
@expects(vec4(true))
fn test_gas_pressure_respects_walls_and_outside(ctx: WorkgroupContext) -> vec4<bool> {
    if WORKGROUP_SIZE != 256u {
        return vec4(true);
    }
    return vec4(
        is_near(load_first(4, 4, 4), 4.8) && is_near(load_first(3, 4, 4), 0.8),
        load_first(5, 4, 4) == 0.0 && is_near(load_first(10, 4, 4), 4.8) && load_first(9, 4, 4) == 0.0,
        load_first(10, 10, 10) == 0.0 && load_first(11, 10, 10) == 0.0,
        is_near(load_first(13, 6, 5), 4.0) && load_first(14, 6, 5) == 0.0 && load_first(14, 6, 6) == 0.0,
    );
}

fn fill_gathered(@builtin(workgroup_id) cell: vec3u) {
    textureStore(outflow_out, cell, vec4f(select(0.0, 64.0, all(cell == vec3u(6u)))));
    textureStore(first_out, cell, vec4f(select(0.0, 1.0, all(cell == vec3u(4u)))));
}

fn gather(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    if WORKGROUP_SIZE == 64u {
        let held = hold_words(ctx);
        let cell = gas_pressure_gather(walls, outflow, first, spacing, group, ctx);
        let is_valid = left_memory_alone(held, ctx);
        if is_valid && ctx.index == 0u {
            textureStore(coarse_out, group, vec4f(cell.walls, cell.outflow));
        }
    }
}

// The coarse cell (1, 1, 1) holds the fine cells 4 to 7 along each axis. The pressure of 1 at
// (4, 4, 4) leaves 6 / 4 to balance there, and takes 1 / 4 from each of the three neighbours in the
// same coarse cell. Together with the outflow of 64, the mean is (64 + 1.5 - 0.75) / 64.
//
// The outside faces at x = 1 and x = 14 carry a weight of 4 / 1.5 = 8/3. The extra coarse layer at
// x = 4 stores the high face.
@texture(walls_out, rgba16float, 16, 16, 16)
@texture_view(walls, walls_out)
@texture(outflow_out, r32float, 16, 16, 16)
@texture_view(outflow, outflow_out)
@texture(first_out, r32float, 16, 16, 16)
@texture_view(first, first_out)
@texture(coarse_out, rgba32float, 5, 5, 5)
@texture_view(coarse, coarse_out)
@setup(open_all, 16, 16, 16)
@setup(fill_gathered, 16, 16, 16)
@setup(gather, 5, 5, 5)
@pipeline_override(SCRATCH_SIZE, 259u)
@expects(vec4(true))
fn test_gas_pressure_gather(ctx: WorkgroupContext) -> vec4<bool> {
    if WORKGROUP_SIZE != 64u {
        return vec4(true);
    }
    let middle = textureLoad(coarse, vec3i(1, 1, 1), 0);
    let low = textureLoad(coarse, vec3i(0, 1, 1), 0);
    let high = textureLoad(coarse, vec3i(4, 1, 1), 0);
    return vec4(
        is_near(middle.w, 1.01171875),
        all(abs(middle.xyz - 1.0) < vec3f(1e-5)),
        is_near(low.x, 8.0 / 3.0) && is_near(textureLoad(coarse, vec3i(1, 1, 0), 0).z, 8.0 / 3.0),
        is_near(high.x, 8.0 / 3.0),
    );
}

// Set the coarse pressure to i + 2j + 4k in the cell (i, j, k), and the fine pressure to 0.5.
fn fill_correction(@builtin(workgroup_id) cell: vec3u) {
    textureStore(first_out, cell, vec4f(0.5));
    if all(cell < vec3u(5u)) {
        textureStore(coarse_out, cell, vec4f(dot(vec3f(cell), vec3f(1.0, 2.0, 4.0))));
    }
}

// Skip the sweeps to isolate the correction added to the initial pressure of 0.5.
fn correct(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    if WORKGROUP_SIZE == 256u {
        let held = hold_words(ctx);
        store_second(gas_pressure_correct(walls, outflow, first, coarse, GasPressureSettings(spacing, 0u, 0u, 1.0), group, ctx), held, ctx);
    }
}

fn correct_shifted(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    if WORKGROUP_SIZE == 256u {
        let held = hold_words(ctx);
        store_second(gas_pressure_correct(walls, outflow, first, coarse, GasPressureSettings(spacing, 4u, 0u, 1.0), group, ctx), held, ctx);
    }
}

// The centre of the fine cell n lies at (n + 0.5) / 4 - 0.5 between coarse centres. For the cell
// (6, 7, 9) that is (1.125, 1.375, 1.875), so the correction is 1.125 + 2.75 + 7.5 = 11.375. For
// (2, 9, 4) it is (0.125, 1.875, 0.625), which gives 6.375. Outside air has no pressure.
fn has_correction() -> vec3<bool> {
    return vec3(
        is_near(load_second(6, 7, 9), 11.875),
        is_near(load_second(2, 9, 4), 6.875),
        load_second(0, 5, 5) == 0.0 && load_second(5, 14, 5) == 0.0,
    );
}

@texture(walls_out, rgba16float, 16, 16, 16)
@texture_view(walls, walls_out)
@texture(outflow_out, r32float, 16, 16, 16)
@texture_view(outflow, outflow_out)
@texture(first_out, r32float, 16, 16, 16)
@texture_view(first, first_out)
@texture(second_out, r32float, 16, 16, 16)
@texture_view(second, second_out)
@texture(coarse_out, rgba32float, 5, 5, 5)
@texture_view(coarse, coarse_out)
@setup(fill_correction, 16, 16, 16)
@setup(correct, 2, 2, 2)
@pipeline_override(SCRATCH_SIZE, 1067u)
@expects(vec3(true))
fn test_gas_pressure_correct(ctx: WorkgroupContext) -> vec3<bool> {
    if WORKGROUP_SIZE != 256u {
        return vec3(true);
    }
    return has_correction();
}

@texture(walls_out, rgba16float, 16, 16, 16)
@texture_view(walls, walls_out)
@texture(outflow_out, r32float, 16, 16, 16)
@texture_view(outflow, outflow_out)
@texture(first_out, r32float, 16, 16, 16)
@texture_view(first, first_out)
@texture(second_out, r32float, 16, 16, 16)
@texture_view(second, second_out)
@texture(coarse_out, rgba32float, 5, 5, 5)
@texture_view(coarse, coarse_out)
@setup(fill_correction, 16, 16, 16)
@setup(correct_shifted, 3, 3, 3)
@pipeline_override(SCRATCH_SIZE, 1067u)
@expects(vec3(true))
fn test_gas_pressure_correct_shifted(ctx: WorkgroupContext) -> vec3<bool> {
    if WORKGROUP_SIZE != 256u {
        return vec3(true);
    }
    return has_correction();
}

fn fill_corners(@builtin(workgroup_id) cell: vec3u) {
    let is_source = all(cell == vec3u(0u)) || all(cell == vec3u(4u, 2u, 2u));
    textureStore(outflow_out, cell, vec4f(select(0.0, -6.0, is_source)));
}

fn relax_coarse(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    if WORKGROUP_SIZE == 256u {
        let held = hold_words(ctx);
        store_first(gas_pressure_relax_coarse(walls, outflow, second, GasPressureSettings(0.5, 0u, 1u, 1.0), group, ctx), held, ctx);
    }
}

// Four fine cells of width 0.5 span one coarse cell of width 2. The source in the first layer
// reaches 6 * 4 / 6 = 4. The last layer stores only face weights, so its pressure stays zero.
@texture(walls_out, rgba16float, 5, 5, 5)
@texture_view(walls, walls_out)
@texture(outflow_out, r32float, 5, 5, 5)
@texture_view(outflow, outflow_out)
@texture(first_out, r32float, 5, 5, 5)
@texture_view(first, first_out)
@texture(second_out, r32float, 5, 5, 5)
@texture_view(second, second_out)
@setup(open_all, 5, 5, 5)
@setup(fill_corners, 5, 5, 5)
@setup(relax_coarse, 1, 1, 1)
@pipeline_override(SCRATCH_SIZE, 1003u)
@expects(vec3(true))
fn test_gas_pressure_relax_coarse(ctx: WorkgroupContext) -> vec3<bool> {
    if WORKGROUP_SIZE != 256u {
        return vec3(true);
    }
    return vec3(
        is_near(load_first(0, 0, 0), 4.0),
        is_near(load_first(0, 1, 0), 2.0 / 3.0),
        load_first(4, 2, 2) == 0.0,
    );
}

// With one word missing, the pass must copy 0.5 into the initially empty output.
// With enough space, the pressure at (8, 6, 6) would rise to 0.5 + 6 × 2² / 6 = 4.5.
@texture(walls_out, rgba16float, 16, 16, 16)
@texture_view(walls, walls_out)
@texture(outflow_out, r32float, 16, 16, 16)
@texture_view(outflow, outflow_out)
@texture(first_out, r32float, 16, 16, 16)
@texture_view(first, first_out)
@texture(second_out, r32float, 16, 16, 16)
@texture_view(second, second_out)
@texture(coarse_out, rgba32float, 5, 5, 5)
@texture_view(coarse, coarse_out)
@setup(open_all, 16, 16, 16)
@setup(fill_edge, 16, 16, 16)
@setup(fill_correction, 16, 16, 16)
@setup(relax_shifted, 3, 3, 3)
@pipeline_override(SCRATCH_SIZE, 1002u)
@expects(vec3(true))
fn test_gas_pressure_relax_without_memory(ctx: WorkgroupContext) -> vec3<bool> {
    if WORKGROUP_SIZE != 256u {
        return vec3(true);
    }
    return vec3(load_second(8, 6, 6) == 0.5, load_second(7, 6, 7) == 0.5, load_second(15, 15, 15) == 0.5);
}

// With one word missing, both pressures must stay at 0.5. Applying the correction would
// raise the pressure at (6, 7, 9) to 0.5 + 11.375 = 11.875.
@texture(walls_out, rgba16float, 16, 16, 16)
@texture_view(walls, walls_out)
@texture(outflow_out, r32float, 16, 16, 16)
@texture_view(outflow, outflow_out)
@texture(first_out, r32float, 16, 16, 16)
@texture_view(first, first_out)
@texture(second_out, r32float, 16, 16, 16)
@texture_view(second, second_out)
@texture(coarse_out, rgba32float, 5, 5, 5)
@texture_view(coarse, coarse_out)
@setup(fill_correction, 16, 16, 16)
@setup(correct, 2, 2, 2)
@pipeline_override(SCRATCH_SIZE, 1066u)
@expects(vec2(true))
fn test_gas_pressure_correct_without_memory(ctx: WorkgroupContext) -> vec2<bool> {
    if WORKGROUP_SIZE != 256u {
        return vec2(true);
    }
    return vec2(load_second(6, 7, 9) == 0.5, load_second(2, 9, 4) == 0.5);
}

fn fill_coarse(@builtin(workgroup_id) cell: vec3u) {
    textureStore(coarse_out, cell, vec4f(3.0));
}

// With one word missing, gather must write zeros. Set each channel to 3 to catch a skipped write.
@texture(walls_out, rgba16float, 16, 16, 16)
@texture_view(walls, walls_out)
@texture(outflow_out, r32float, 16, 16, 16)
@texture_view(outflow, outflow_out)
@texture(first_out, r32float, 16, 16, 16)
@texture_view(first, first_out)
@texture(coarse_out, rgba32float, 5, 5, 5)
@texture_view(coarse, coarse_out)
@setup(open_all, 16, 16, 16)
@setup(fill_gathered, 16, 16, 16)
@setup(fill_coarse, 5, 5, 5)
@setup(gather, 5, 5, 5)
@pipeline_override(SCRATCH_SIZE, 258u)
@expects(true)
fn test_gas_pressure_gather_without_memory(ctx: WorkgroupContext) -> bool {
    if WORKGROUP_SIZE != 64u {
        return true;
    }
    return all(textureLoad(coarse, vec3i(1, 1, 1), 0) == vec4f(0.0));
}

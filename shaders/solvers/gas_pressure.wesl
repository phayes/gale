//! Compute the pressure needed to balance airflow in smoke, mist and fire simulations.
//!
//! After `gale_gpu::solvers::gas` moves the air, some cells receive more air than they lose. Others
//! lose more than they receive. Use the pressure difference across each face to correct the air
//! speed there.
//!
//! Run `gas_pressure_relax` twice per step. Each workgroup updates a block of 8 × 8 × 8 cells. Use
//! `shift = 0` first, then `shift = 4` to put cells on opposite sides of a block boundary in the
//! same block. Swap the input and output pressure textures between passes.
//!
//! ```wesl
//! import gale_gpu::solvers::gas_pressure::{GasPressureSettings, gas_pressure_relax};
//! import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
//!
//! @group(0) @binding(0) var walls: texture_3d<f32>;
//! @group(0) @binding(1) var outflow: texture_3d<f32>;
//! @group(0) @binding(2) var pressure: texture_3d<f32>;
//! @group(0) @binding(3) var pressure_out: texture_storage_3d<r32float, write>;
//!
//! // Use `shift = 0` for the first pipeline and `shift = 4` for the second.
//! override shift: u32 = 0;
//!
//! // Each cell is 1/16 m wide. Set `WORKGROUP_SIZE` to 256 when you create the pipelines.
//! @compute @workgroup_size(WORKGROUP_SIZE)
//! fn relax_pressure(@builtin(workgroup_id) group: vec3u, ctx: WorkgroupContext) {
//!     let settings = GasPressureSettings(0.0625, shift, 4u, 1.5);
//!     let updated = gas_pressure_relax(walls, outflow, pressure, settings, group, ctx);
//!     for (var i = 0; i < 2; i++) {
//!         if updated.in_grid[i] {
//!             textureStore(pressure_out, updated.first + vec3i(0, 0, i), vec4f(updated.pressure[i]));
//!         }
//!     }
//! }
//! ```
//!
//! ### Prepare the textures
//!
//! Use one texel per cell at mip level 0. Reserve the first layer and the last two layers along
//! each axis for outside air, as in `gale_gpu::solvers::gas`.
//!
//! | Texture | Format | Contents |
//! |---|---|---|
//! | `walls` | `rgba16float` | Fraction open on each low x, y and z face, from `gas_open` |
//! | `outflow` | `r32float` | Net outflow in cell volumes per second |
//! | `pressure` | two `r32float` textures | Pressure times `dt` divided by air density |
//!
//! Use `nibe_gpu::diff::stencil::face_divergence_3d` to compute outgoing flow minus incoming flow.
//! For expanding gas, subtract the expansion rate before storing `outflow`.
//!
//! Start with zero pressure. After the last pass, compute the pressure gradient with
//! `nibe_gpu::diff::stencil::face_gradient_3d` and pass it to `gas_release`. Keep the pressure as
//! the starting point for the next step.
//!
//! ### Dispatch
//!
//! Set `WORKGROUP_SIZE` to the number of invocations that work together in one group. Compute the
//! number of groups separately for x, y and z. Use the fine grid size `n` along that axis, except
//! for `gas_pressure_relax_coarse`. For that pass, count coarse cells including the extra layer.
//!
//! | Function | `WORKGROUP_SIZE` | Workgroups per axis of size `n` |
//! |---|---|---|
//! | `gas_pressure_relax` | 256 | `(n + shift) / 8`, rounded up |
//! | `gas_pressure_correct` | 256 | `(n + shift) / 8`, rounded up |
//! | `gas_pressure_relax_coarse` | 256 | `(n + shift) / 8`, rounded up |
//! | `gas_pressure_gather` | 64 | `n / 4 + 1` |
//!
//! ### Choose the settings
//!
//! For smoke and mist, start with one pair of passes per step. Use 4 sweeps per pass and a
//! relaxation of 1.5. A sweep updates each cell in the block once. With fewer than 2 sweeps, errors
//! can accumulate until the smoke breaks apart.
//!
//! On an Apple M1 Max, one pair took 155 microseconds for 64 × 96 × 64 cells. Updating the entire
//! grid 8 times without blocks took 655 microseconds.
//!
//! ### Fire, explosions and large grids
//!
//! For rapidly expanding gas or grids with more than about 100 cells along any axis, use a second,
//! coarser grid. Each coarse cell covers 4 × 4 × 4 fine cells, so pressure changes travel farther
//! in each pass.
//!
//! Each fine grid dimension `n` must be a multiple of 4. Allocate a second set of textures in the
//! same formats with `n / 4 + 1` texels along that axis. The extra layer stores the openings at the
//! far edge.
//!
//! Run these passes for each pair of fine grid updates.
//!
//! 1. Call `gas_pressure_gather` to measure how much flow the current pressure still leaves
//!    unbalanced. Store the coarse openings and outflow and clear the coarse pressure to zero.
//! 2. Call `gas_pressure_relax_coarse` twice with 8 sweeps per pass. Use shifts of 0 and 4 in that
//!    order and swap the coarse pressure textures between passes.
//! 3. Call `gas_pressure_correct` with shift 0 to apply the coarse result and update the fine grid.
//! 4. Swap the fine pressure textures and call `gas_pressure_relax` with shift 4.
//!
//! For a steady fire, use one such pair per step. It took 280 microseconds on the same device and
//! grid. Use two pairs per step during an explosion and for one second afterwards.
//!
//! See `examples/shaders/gas_balance.wesl` and `demo/gas_grid.js` for a complete example.
//!
//! ### Shared memory
//!
//! Each workgroup uses `workgroup::scratch` to share temporary values. When you create the
//! pipeline, set `SCRATCH_SIZE` to at least the number of 32-bit words below. Add any words your
//! code keeps during the call. The solver releases its words before it returns.
//!
//! | Function | Words |
//! |---|---|
//! | `gas_pressure_relax` | 1000 |
//! | `gas_pressure_relax_coarse` | 1000 |
//! | `gas_pressure_correct` | 1064 |
//! | `gas_pressure_gather` | 256 |
//!
//! With no other words in use, the default of 4 words per invocation covers every pass except
//! `gas_pressure_correct`. Set `SCRATCH_SIZE` to 1064 for that pass. These sizes apply to any grid.
//!
//! If there is too little space, pressure updates return the input pressures and
//! `gas_pressure_gather` returns zeros. Use `workgroup::scratch::scratch_report_exhaustion` to
//! find out how many more words you need.
//!
//! All invocations in a workgroup must make the same calls in the same order. Even invocations
//! outside the grid must participate. Check which cells to write after the call.
//!
//! Before creating the pipelines, check for the WGSL feature `unrestricted_pointer_parameters`.
//! If it is missing, use the slower, deprecated method in `gale_gpu::solvers::gas`.
//!
//! ### Limits
//!
//! - The coarse grid averages the openings on each face. Behind walls thinner than about four fine
//!   cells, it can initially push air the wrong way. The fine passes correct this.
//! - Pressure fades in a cell with no open faces.
//! - If gas keeps expanding in a sealed space, the excess air has nowhere to go and pressure keeps
//!   rising.

import gale_gpu::solvers::gas::{gas_inner_faces, gas_is_outside};
import nibe_gpu::math::interpolation::trilinear_f32;
import nibe_gpu::memory::index::{flatten_3d, unflatten_3d};
import workgroup::arena::allocation_ok;
import workgroup::context::WorkgroupContext;
import workgroup::scratch::{scratch, scratch_acquire, scratch_release};

/// Settings for one pressure pass. Use the same values in every invocation.
public struct GasPressureSettings {
    /// Width of a fine cell in length units. Use the same positive spacing as for moving the gas,
    /// even in coarse passes.
    spacing: f32,
    /// How many cells to shift each block towards the origin along all three axes. Alternate
    /// between 0 and 4.
    shift: u32,
    /// Updates per cell in this pass. Start with 4 on the fine grid and 8 on the coarse grid.
    sweeps: u32,
    /// Multiplier for each pressure adjustment. Use a value from 1 up to but excluding 2. A value
    /// of 1 applies the computed change exactly. Try 1.5 to balance the flow in fewer sweeps.
    relaxation: f32,
}

/// Pressure results for two adjacent cells along the z axis.
public struct GasPressureCells {
    /// Coordinates of the first cell. Add 1 to z for the second cell.
    first: vec3i,
    /// Updated pressures in cell order, in square length units per second.
    pressure: vec2f,
    /// Store `pressure[i]` only if `in_grid[i]` is true. A shifted block can extend past the grid.
    in_grid: vec2<bool>,
}

/// Inputs for one coarse cell, computed by `gas_pressure_gather`.
public struct GasCoarseCell {
    /// Weights for the low x, y and z faces. These average the open fractions and can reach 8/3 at
    /// the grid boundary. Store them without clamping.
    walls: vec3f,
    /// Average net outflow left after accounting for fine grid pressure, in cell volumes per
    /// second.
    outflow: f32,
}

// Keep one layer of neighbours on each side so cells at the edge can read their pressures.
// The 8 × 8 × 8 block and its neighbours take 10 × 10 × 10 words.
const block = 8u;
const padded = vec3u(block + 2u);
const padded_count = padded.x * padded.y * padded.z;
const block_lanes = 256u;

// Fine cells along each side of a coarse cell.
const coarse_width = 4u;

// A block spans two coarse cells per axis. Include one more on each side to blend corrections
// near the edges. Store these pressures after the padded block.
const surrounding = vec3u(block / coarse_width + 2u);
const surrounding_count = surrounding.x * surrounding.y * surrounding.z;

// One invocation per fine cell stores three face weights and the remaining net outflow.
const gathered_count = coarse_width * coarse_width * coarse_width;

// Outside air is about 1.5 fine cells from the outermost coarse centre. Weight that face by 4 / 1.5
// to account for the shorter distance and prevent pressure from building up at the edge.
const edge_factor = f32(coarse_width) / 1.5;

/// Updates pressure in an 8 × 8 × 8 block of fine cells. Each invocation returns the pressures
/// of two neighbours along the z axis.
///
/// Use the same dimensions for `walls`, `outflow` and `pressure`. In a compute shader, have all
/// 256 invocations in each workgroup pass `workgroup_id` as `group` and their own `ctx`.
///
/// Write only the results marked `in_grid`. Use a separate output texture so other blocks can
/// still read the original pressures.
@must_use
public fn gas_pressure_relax(
    walls: texture_3d<f32>,
    outflow: texture_3d<f32>,
    pressure: texture_3d<f32>,
    settings: GasPressureSettings,
    group: vec3u,
    ctx: WorkgroupContext,
) -> GasPressureCells {
    return load_and_relax(walls, outflow, pressure, settings, group, ctx, false);
}

/// Computes a pressure correction for two cells per invocation on the coarse grid.
///
/// Call it like `gas_pressure_relax` with the coarse `walls` and `outflow` from
/// `gas_pressure_gather`. Keep `settings.spacing` equal to the fine cell width. Start with zero
/// coarse pressure and use the first pass's output as the second pass's input.
@must_use
public fn gas_pressure_relax_coarse(
    walls: texture_3d<f32>,
    outflow: texture_3d<f32>,
    pressure: texture_3d<f32>,
    settings: GasPressureSettings,
    group: vec3u,
    ctx: WorkgroupContext,
) -> GasPressureCells {
    var coarse = settings;
    coarse.spacing *= f32(coarse_width);
    return load_and_relax(walls, outflow, pressure, coarse, group, ctx, true);
}

/// Adds the coarse grid correction to the fine pressures, then updates the fine block.
///
/// Use this for the first fine pass with `shift = 0`. Pass the final pressure texture from
/// `gas_pressure_relax_coarse` as `correction`. Follow `gas_pressure_relax` for the other inputs,
/// workgroup size and output. Reserve at least 1064 words of shared memory for this call.
@must_use
public fn gas_pressure_correct(
    walls: texture_3d<f32>,
    outflow: texture_3d<f32>,
    pressure: texture_3d<f32>,
    correction: texture_3d<f32>,
    settings: GasPressureSettings,
    group: vec3u,
    ctx: WorkgroupContext,
) -> GasPressureCells {
    let corner = block_corner(group, settings.shift);
    let region = scratch_acquire(padded_count + surrounding_count, ctx);
    var cells: GasPressureCells;
    if allocation_ok(region) {
        load_corrected_block(pressure, correction, corner, region.first, ctx.index);
        cells = relax_block(walls, outflow, settings, corner, region.first, ctx.index, false);
    } else {
        cells = current_cells(pressure, corner, ctx.index);
    }
    _ = scratch_release(region, ctx);
    return cells;
}

/// Combines 4 × 4 × 4 fine cells into one coarse cell. The result describes the open faces and
/// how much flow the fine grid pressure still leaves unbalanced.
///
/// Use the fine grid textures and set `spacing` to the positive width of a fine cell in length
/// units. In a compute shader, have all 64 invocations in each workgroup pass `workgroup_id` as
/// `group` and their own `ctx`.
///
/// Only invocation 0 has the full result. Have it write `walls` and `outflow` at `group` in the
/// coarse textures and set the coarse pressure there to zero.
@must_use
public fn gas_pressure_gather(
    walls: texture_3d<f32>,
    outflow: texture_3d<f32>,
    pressure: texture_3d<f32>,
    spacing: f32,
    group: vec3u,
    ctx: WorkgroupContext,
) -> GasCoarseCell {
    let region = scratch_acquire(4u * gathered_count, ctx);
    var total = vec4f(0.0);
    if allocation_ok(region) {
        let part = coarse_part(walls, outflow, pressure, spacing, group, ctx.index);
        total = add_parts(part, region.first, ctx.index);
    }
    _ = scratch_release(region, ctx);
    return GasCoarseCell(total.xyz, total.w);
}

// Each fine cell contributes to the average outflow in w. Cells on the low faces also contribute
// to the corresponding face weights in x, y and z.
fn coarse_part(
    walls: texture_3d<f32>,
    outflow: texture_3d<f32>,
    pressure: texture_3d<f32>,
    spacing: f32,
    group: vec3u,
    index: u32,
) -> vec4f {
    let dims = textureDimensions(pressure);
    let lane = unflatten_3d(index, vec3u(coarse_width));
    let cell = group * coarse_width + lane;
    var part = vec4f(0.0);
    if all(cell < dims) && !gas_is_outside(cell, dims) {
        part.w = unbalanced_flow(walls, outflow, pressure, spacing, cell) / f32(gathered_count);
    }

    // At each end of the grid, sample the face where the simulated air meets outside air.
    for (var axis = 0u; axis < 3u; axis++) {
        if lane[axis] != 0u {
            continue;
        }
        var face = cell;
        face[axis] = clamp(face[axis], 1u, dims[axis] - 2u);
        if gas_inner_faces(face, dims)[axis] {
            let factor = select(edge_factor, 1.0, face[axis] == cell[axis]);
            part[axis] = factor * textureLoad(walls, face, 0)[axis] / f32(coarse_width * coarse_width);
        }
    }
    return part;
}

// Combine the fine cells into one coarse result. Only invocation 0 gets the full sum.
fn add_parts(part: vec4f, first_word: u32, index: u32) -> vec4f {
    store_part(first_word, index, part);
    workgroupBarrier();

    // The first invocation in each row sums that row. Invocation 0 then sums the row totals.
    var total = part;
    if index % coarse_width == 0u {
        for (var i = 1u; i < coarse_width; i++) {
            total += load_part(first_word, index + i);
        }
        store_part(first_word, index, total);
    }
    workgroupBarrier();
    if index == 0u {
        for (var i = coarse_width; i < gathered_count; i += coarse_width) {
            total += load_part(first_word, i);
        }
    }
    return total;
}

fn load_part(first_word: u32, lane: u32) -> vec4f {
    let word = first_word + 4u * lane;
    return bitcast<vec4f>(vec4u(scratch[word], scratch[word + 1u], scratch[word + 2u], scratch[word + 3u]));
}

fn store_part(first_word: u32, lane: u32, part: vec4f) {
    let word = first_word + 4u * lane;
    let words = bitcast<vec4u>(part);
    for (var i = 0u; i < 4u; i++) {
        scratch[word + i] = words[i];
    }
}

// Update one block, or return the current pressure if scratch memory runs out.
fn load_and_relax(
    walls: texture_3d<f32>,
    outflow: texture_3d<f32>,
    pressure: texture_3d<f32>,
    settings: GasPressureSettings,
    group: vec3u,
    ctx: WorkgroupContext,
    is_coarse: bool,
) -> GasPressureCells {
    let corner = block_corner(group, settings.shift);
    let region = scratch_acquire(padded_count, ctx);
    var cells: GasPressureCells;
    if allocation_ok(region) {
        load_block(pressure, corner, region.first, ctx.index);
        cells = relax_block(walls, outflow, settings, corner, region.first, ctx.index, is_coarse);
    } else {
        cells = current_cells(pressure, corner, ctx.index);
    }
    _ = scratch_release(region, ctx);
    return cells;
}

// A shifted block can start at negative coordinates.
fn block_corner(group: vec3u, shift: u32) -> vec3i {
    return vec3i(group * block) - vec3i(i32(shift));
}

fn is_within(cell: vec3i, dims: vec3u) -> bool {
    return all(cell >= vec3i(0)) && all(cell < vec3i(dims));
}

// Return a step of one cell along axis 0 (x), 1 (y) or 2 (z).
fn step_along(axis: u32) -> vec3u {
    return vec3u(vec3(0u, 1u, 2u) == vec3u(axis));
}

fn load_value(word: u32) -> f32 {
    return bitcast<f32>(scratch[word]);
}

fn store_value(word: u32, value: f32) {
    scratch[word] = bitcast<u32>(value);
}

// Find the first cell relative to the block corner. The second is one cell farther along z.
fn first_in_block(index: u32) -> vec3u {
    let lane = unflatten_3d(index, vec3u(block, block, block / 2u));
    return vec3u(lane.xy, 2u * lane.z);
}

// Pair the two pressures with their grid position and flag which cells are safe to write.
fn block_cells(corner: vec3i, index: u32, pressure: vec2f, dims: vec3u) -> GasPressureCells {
    let cell = corner + vec3i(first_in_block(index));
    return GasPressureCells(
        cell,
        pressure,
        vec2(is_within(cell, dims), is_within(cell + vec3i(0, 0, 1), dims)),
    );
}

// If the block does not fit in shared memory, copy both pressures from the input texture.
fn current_cells(pressure: texture_3d<f32>, corner: vec3i, index: u32) -> GasPressureCells {
    let cell = corner + vec3i(first_in_block(index));
    let values = vec2f(
        textureLoad(pressure, cell, 0).x,
        textureLoad(pressure, cell + vec3i(0, 0, 1), 0).x,
    );
    return block_cells(corner, index, values, textureDimensions(pressure));
}

// Copy the pressure in and around the block. Pressure outside the grid is zero.
fn load_block(pressure: texture_3d<f32>, corner: vec3i, first_word: u32, index: u32) {
    let dims = textureDimensions(pressure);
    for (var i = index; i < padded_count; i += block_lanes) {
        let cell = corner + vec3i(unflatten_3d(i, padded)) - 1;
        store_value(first_word + i, select(0.0, textureLoad(pressure, cell, 0).x, is_within(cell, dims)));
    }
}

// Add the coarse correction as we load the fine block and its neighbours. Keep outside air at zero.
fn load_corrected_block(
    pressure: texture_3d<f32>,
    correction: texture_3d<f32>,
    corner: vec3i,
    first_word: u32,
    index: u32,
) {
    // Extend the nearest coarse pressure to the boundary. The extra layer only stores face weights.
    let low = corner / i32(coarse_width) - 1;
    let first_correction = first_word + padded_count;
    if index < surrounding_count {
        let last = vec3i(textureDimensions(correction)) - 2;
        let cell = clamp(low + vec3i(unflatten_3d(index, surrounding)), vec3i(0), last);
        store_value(first_correction + index, textureLoad(correction, cell, 0).x);
    }
    workgroupBarrier();

    let dims = textureDimensions(pressure);
    for (var i = index; i < padded_count; i += block_lanes) {
        let cell = corner + vec3i(unflatten_3d(i, padded)) - 1;
        var value = 0.0;
        if is_within(cell, dims) && !gas_is_outside(vec3u(cell), dims) {
            let place = (vec3f(cell) + 0.5) / f32(coarse_width) - 0.5 - vec3f(low);
            value = textureLoad(pressure, cell, 0).x + blend_corrections(first_correction, place);
        }
        store_value(first_word + i, value);
    }
}

// Blend the corrections at the eight coarse cell centres around the fine cell. Measure `place`
// in coarse cell widths from the first stored centre.
fn blend_corrections(first_correction: u32, place: vec3f) -> f32 {
    let at = first_correction + flatten_3d(vec3u(place), surrounding);
    let up = surrounding.x;
    let far = surrounding.x * surrounding.y;
    return trilinear_f32(
        load_value(at),
        load_value(at + 1u),
        load_value(at + up),
        load_value(at + up + 1u),
        load_value(at + far),
        load_value(at + far + 1u),
        load_value(at + far + up),
        load_value(at + far + up + 1u),
        fract(place),
    );
}

// Update the block in shared memory, then return the pressure of this invocation's cells.
//
// Each invocation handles two consecutive cells along z. Update cells whose coordinates sum to an
// even number first, then the odd ones. Cells updated together never share a face, so they can read
// their neighbours safely.
fn relax_block(
    walls: texture_3d<f32>,
    outflow: texture_3d<f32>,
    settings: GasPressureSettings,
    corner: vec3i,
    first_word: u32,
    index: u32,
    is_coarse: bool,
) -> GasPressureCells {
    let dims = textureDimensions(walls);
    let first = first_in_block(index);

    // Compute the face weights and outflow adjustment once for all sweeps. With all faces closed,
    // these terms vanish and the old pressure decays.
    var low_share: array<vec3f, 2>;
    var high_share: array<vec3f, 2>;
    var change: array<f32, 2>;
    var is_fixed: array<bool, 2>;
    for (var i = 0u; i < 2u; i++) {
        let cell = corner + vec3i(first) + vec3i(0, 0, i32(i));

        // The last layer of the coarse grid only holds the openings on its far side.
        is_fixed[i] = !is_within(cell, dims);
        is_fixed[i] |= select(gas_is_outside(vec3u(cell), dims), any(vec3u(cell) + 1u == dims), is_coarse);
        if is_fixed[i] {
            continue;
        }
        let low_open = textureLoad(walls, cell, 0).xyz;
        var high_open: vec3f;
        for (var axis = 0u; axis < 3u; axis++) {
            high_open[axis] = textureLoad(walls, vec3u(cell) + step_along(axis), 0)[axis];
        }
        let total = dot(low_open + high_open, vec3f(1.0));
        let scale = select(settings.relaxation / max(total, 1e-30), 0.0, total == 0.0);
        low_share[i] = scale * low_open;
        high_share[i] = scale * high_open;
        change[i] = scale * settings.spacing * settings.spacing * textureLoad(outflow, cell, 0).x;
    }
    workgroupBarrier();

    // The first cell has even z. Both shifts are even, so x and y alone determine which cell to
    // update first. Wait after each half sweep so neighbours see the new pressures.
    let parity = (first.x + first.y) % 2u;
    let own = first_word + flatten_3d(first + 1u, padded);
    let layer = padded.x * padded.y;
    for (var half = 0u; half < 2u * settings.sweeps; half++) {
        let i = (parity + half) % 2u;
        if !is_fixed[i] {
            let at = own + i * layer;
            let low = vec3f(load_value(at - 1u), load_value(at - padded.x), load_value(at - layer));
            let high = vec3f(load_value(at + 1u), load_value(at + padded.x), load_value(at + layer));
            let solved = dot(low_share[i], low) + dot(high_share[i], high) - change[i];
            store_value(at, (1.0 - settings.relaxation) * load_value(at) + solved);
        }
        workgroupBarrier();
    }
    return block_cells(corner, index, vec2f(load_value(own), load_value(own + layer)), dims);
}

// Net outflow remaining after applying the pressure differences across all six faces, in cell
// volumes per second.
fn unbalanced_flow(
    walls: texture_3d<f32>,
    outflow: texture_3d<f32>,
    pressure: texture_3d<f32>,
    spacing: f32,
    cell: vec3u,
) -> f32 {
    let own = textureLoad(pressure, cell, 0).x;
    let low_open = textureLoad(walls, cell, 0);
    var balanced = 0.0;
    for (var axis = 0u; axis < 3u; axis++) {
        let next = step_along(axis);
        balanced += low_open[axis] * (textureLoad(pressure, cell - next, 0).x - own);
        balanced += textureLoad(walls, cell + next, 0)[axis] * (textureLoad(pressure, cell + next, 0).x - own);
    }
    return textureLoad(outflow, cell, 0).x - balanced / (spacing * spacing);
}

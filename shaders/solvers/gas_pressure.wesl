//! Find the pressure that keeps smoke, mist or fire from piling up, much faster than cell by cell.
//!
//! `gale_gpu::solvers::gas` moves the air. After each step, more air flows into some cells than out
//! of them. This module finds the pressure that evens this out. It splits the grid into blocks of
//! 8 × 8 × 8 cells. Each workgroup copies one block into fast shared memory and updates it several
//! times before writing it back.
//!
//! Run two passes per step. They read one texture and write another, then the other way round. The
//! second pass moves the blocks by half their width, so that no cell always lies at an edge.
//!
//! ```wesl
//! import gale_gpu::solvers::gas_pressure::{GasPressureSettings, gas_pressure_relax};
//!
//! @group(0) @binding(0) var walls: texture_3d<f32>;
//! @group(0) @binding(1) var outflow: texture_3d<f32>;
//! @group(0) @binding(2) var pressure: texture_3d<f32>;
//! @group(0) @binding(3) var pressure_out: texture_storage_3d<r32float, write>;
//!
//! // Create one pipeline with a shift of 0 and one with a shift of 4.
//! override shift: u32 = 0;
//!
//! // Each cell is 1/16 m wide.
//! @compute @workgroup_size(8, 8, 4)
//! fn relax_pressure(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) index: u32) {
//!     let settings = GasPressureSettings(0.0625, shift, 4u, 1.5);
//!     let updated = gas_pressure_relax(walls, outflow, pressure, settings, group, index);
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
//! All textures have one texel per cell, with outside air around the grid as
//! `gale_gpu::solvers::gas` describes. The functions read mip level 0.
//!
//! | Texture | Format | Contents |
//! |---|---|---|
//! | `walls` | `rgba16float` | Open fraction of the low x, y and z faces, from `gas_open` |
//! | `outflow` | `r32float` | Air that leaves the cell minus air that enters it, in cell volumes per second |
//! | `pressure` | two of `r32float` | Pressure times `dt`, divided by the density of the air |
//!
//! Work out `outflow` with `nibe_gpu::diff::stencil::face_divergence_3d`. If gas expands, as in a
//! fire, subtract the expansion. Keep the pressure for the next step, which starts from it. Set it
//! to zero before the first step. Afterwards, pass the pressure to `gas_release`.
//!
//! ### Dispatch
//!
//! | Function | Workgroup size | Workgroups along an axis with `n` cells |
//! |---|---|---|
//! | `gas_pressure_relax`, `gas_pressure_correct`, `gas_pressure_relax_coarse` | 8, 8, 4 | `(n + shift) / 8`, rounded up |
//! | `gas_pressure_gather` | 4, 4, 4 | `n / 4 + 1` |
//!
//! ### Choose the settings
//!
//! Smoke and mist need one pair of passes with 4 sweeps and a relaxation of 1.5. With fewer than 2
//! sweeps, errors build up from step to step until the smoke breaks apart. On an Apple M1 Max, a
//! pair took 155 microseconds for 64 × 96 × 64 cells. Updating the whole grid 8 times without blocks
//! took 655.
//!
//! ### Violent flows and large grids
//!
//! Blocks need many passes to carry pressure across a grid. Explosions need more than that, and so
//! do grids with more than about 100 cells along an axis. Add a coarse grid with a quarter of the
//! cells along each axis:
//!
//! 1. `gas_pressure_gather` adds up the flow that is not balanced yet. Store it, and set the coarse
//!    pressure to zero.
//! 2. `gas_pressure_relax_coarse` runs twice, with a shift of 0 and then 4. Use 8 sweeps.
//! 3. `gas_pressure_correct` replaces the first `gas_pressure_relax`. It also adds the coarse
//!    pressure.
//!
//! The coarse textures have `n / 4 + 1` texels along an axis with `n` cells. `n` must be a multiple
//! of 4. Use the formats from the table above.
//!
//! One pair with a coarse grid took 280 microseconds in the same grid. That is enough for a fire that
//! burns steadily. Run two pairs during an explosion and for a second afterwards.
//!
//! `examples/shaders/gas_passes.wesl` and `demo/gas_grid.js` show all passes.
//!
//! ### Shared memory
//!
//! These functions use workgroup memory of their own, up to 4256 bytes. They don't use
//! `workgroup::scratch` and need no optional language feature.
//!
//! Every invocation in the workgroup must call the function, outside any condition that differs
//! between them. Call only one of these functions per dispatch.
//!
//! ### Limits
//!
//! - The coarse grid only sees how open its faces are on average. Behind walls thinner than about
//!   four cells, it can push air the wrong way at first. The passes that follow correct that.
//! - A cell without any open face loses its pressure over time.
//! - Air trapped in a space without openings can't be balanced. Its pressure keeps growing.

import gale_gpu::solvers::gas::{gas_inner_faces, gas_is_outside};
import nibe_gpu::math::interpolation::trilinear_f32;
import nibe_gpu::memory::index::{flatten_3d, unflatten_3d};

/// How to update the pressure in each pass. All fields must be the same in every invocation.
public struct GasPressureSettings {
    /// Width of a cell of the fine grid in length units, the same as for moving the gas. Must be
    /// positive. Use the same value in the coarse grid.
    spacing: f32,
    /// Number of cells to move the blocks towards the origin. Use 0 and 4 in turn.
    shift: u32,
    /// Number of times to update every cell of a block. Use 4, or 8 in the coarse grid.
    sweeps: u32,
    /// How far each update goes, from 1 up to but not including 2. Values above 1 overshoot, which
    /// usually needs fewer sweeps. Use 1.5.
    relaxation: f32,
}

/// New pressure of two cells that are neighbours along z.
public struct GasPressureCells {
    /// The first cell. The second is one further along z.
    first: vec3i,
    /// Pressure of the first and the second cell.
    pressure: vec2f,
    /// Whether each of the two cells lies in the grid. Don't store the pressure of the others.
    in_grid: vec2<bool>,
}

/// One cell of the coarse grid.
public struct GasCoarseCell {
    /// How open the low x, y and z faces are. Up to 8/3 at the edge of the grid.
    walls: vec3f,
    /// Mean flow out of the fine cells that their pressure doesn't balance, in cell volumes per
    /// second.
    outflow: f32,
}

// Cells along each side of a block, without and with one layer of neighbours.
const block = 8u;
const padded = vec3u(block + 2u);
const padded_count = padded.x * padded.y * padded.z;
const block_lanes = 256u;

// Pressure in and around the block.
var<workgroup> nearby: array<f32, padded_count>;

// Fine cells along each side of a coarse cell.
const coarse_width = 4u;

// Pressure of the coarse cells whose centres surround a block.
const surrounding = vec3u(block / coarse_width + 2u);
const surrounding_count = surrounding.x * surrounding.y * surrounding.z;
var<workgroup> corrections: array<f32, surrounding_count>;

// Averages of the open fraction in the first three components and of the outflow in the last.
const gathered_count = coarse_width * coarse_width * coarse_width;
var<workgroup> gathered: array<vec4f, gathered_count>;

// The centre of an outermost coarse cell is about 1.5 fine cells away from the outside air, not
// `coarse_width`. Its outer face therefore counts for that many times more. Without this, the
// coarse pressure overshoots there and can grow with every step.
const edge_factor = f32(coarse_width) / 1.5;

/// Updates the pressure of one block and returns the new pressure of this invocation's two cells.
///
/// - Read the introduction for the contents of `walls`, `outflow` and `pressure`. All textures must
///   have the same size.
/// - `group` is the `workgroup_id` and `index` the `local_invocation_index` of an entry point with
///   `@workgroup_size(8, 8, 4)`.
///
/// Store the result in another texture than `pressure`, as the introduction shows.
@must_use
public fn gas_pressure_relax(
    walls: texture_3d<f32>,
    outflow: texture_3d<f32>,
    pressure: texture_3d<f32>,
    settings: GasPressureSettings,
    group: vec3u,
    index: u32,
) -> GasPressureCells {
    let corner = block_corner(group, settings.shift);
    load_block(pressure, corner, index);
    return relax_block(walls, outflow, settings, corner, index, false);
}

/// Updates the pressure of one block of the coarse grid and returns the new pressure of this
/// invocation's two cells.
///
/// Pass the `walls`, `outflow` and `pressure` that you stored after `gas_pressure_gather`.
/// Otherwise, call it like `gas_pressure_relax`.
@must_use
public fn gas_pressure_relax_coarse(
    walls: texture_3d<f32>,
    outflow: texture_3d<f32>,
    pressure: texture_3d<f32>,
    settings: GasPressureSettings,
    group: vec3u,
    index: u32,
) -> GasPressureCells {
    let corner = block_corner(group, settings.shift);
    load_block(pressure, corner, index);
    var coarse = settings;
    coarse.spacing *= f32(coarse_width);
    return relax_block(walls, outflow, coarse, corner, index, true);
}

/// Adds the coarse pressure `correction` to one block of the fine grid, then updates the block like
/// `gas_pressure_relax`.
///
/// Pass the last result of `gas_pressure_relax_coarse` as `correction`, and textures of the fine
/// grid for the rest.
@must_use
public fn gas_pressure_correct(
    walls: texture_3d<f32>,
    outflow: texture_3d<f32>,
    pressure: texture_3d<f32>,
    correction: texture_3d<f32>,
    settings: GasPressureSettings,
    group: vec3u,
    index: u32,
) -> GasPressureCells {
    // Copy the coarse cells once per block. Repeat the outermost ones beyond the grid.
    let corner = block_corner(group, settings.shift);
    let low = corner / i32(coarse_width) - 1;
    if index < surrounding_count {
        let last = vec3i(textureDimensions(correction)) - 2;
        let cell = clamp(low + vec3i(unflatten_3d(index, surrounding)), vec3i(0), last);
        corrections[index] = textureLoad(correction, cell, 0).x;
    }
    workgroupBarrier();

    let dims = textureDimensions(pressure);
    for (var i = index; i < padded_count; i += block_lanes) {
        let cell = corner + vec3i(unflatten_3d(i, padded)) - 1;
        nearby[i] = 0.0;
        if is_within(cell, dims) && !gas_is_outside(vec3u(cell), dims) {
            let place = (vec3f(cell) + 0.5) / f32(coarse_width) - 0.5 - vec3f(low);
            nearby[i] = textureLoad(pressure, cell, 0).x + blend_corrections(place);
        }
    }
    return relax_block(walls, outflow, settings, corner, index, false);
}

/// Returns one cell of the coarse grid, made from 4 × 4 × 4 fine cells. **Only invocation 0 gets
/// the result.** Let it store the cell at `group` in the coarse textures, along with a pressure of
/// zero.
///
/// - `walls`, `outflow` and `pressure` belong to the fine grid, and `spacing` is the width of its
///   cells in length units.
/// - `group` is the `workgroup_id` and `index` the `local_invocation_index` of an entry point with
///   `@workgroup_size(4, 4, 4)`.
@must_use
public fn gas_pressure_gather(
    walls: texture_3d<f32>,
    outflow: texture_3d<f32>,
    pressure: texture_3d<f32>,
    spacing: f32,
    group: vec3u,
    index: u32,
) -> GasCoarseCell {
    let dims = textureDimensions(pressure);
    let lane = unflatten_3d(index, vec3u(coarse_width));
    let cell = group * coarse_width + lane;
    var part = vec4f(0.0);
    if all(cell < dims) && !gas_is_outside(cell, dims) {
        part.w = unbalanced_flow(walls, outflow, pressure, spacing, cell) / f32(gathered_count);
    }

    // Outside air touches the outermost inner cells, so read those faces at the edges.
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
    gathered[index] = part;
    workgroupBarrier();

    // Add up each row, then add up the rows.
    if lane.x == 0u {
        for (var i = 1u; i < coarse_width; i++) {
            part += gathered[index + i];
        }
        gathered[index] = part;
    }
    workgroupBarrier();
    if index == 0u {
        for (var i = coarse_width; i < gathered_count; i += coarse_width) {
            part += gathered[i];
        }
    }
    return GasCoarseCell(part.xyz, part.w);
}

// Return the first cell of a block. It lies outside the grid where a shifted block sticks out.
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

// Copy the pressure in and around the block. Pressure outside the grid is zero.
fn load_block(pressure: texture_3d<f32>, corner: vec3i, index: u32) {
    let dims = textureDimensions(pressure);
    for (var i = index; i < padded_count; i += block_lanes) {
        let cell = corner + vec3i(unflatten_3d(i, padded)) - 1;
        nearby[i] = select(0.0, textureLoad(pressure, cell, 0).x, is_within(cell, dims));
    }
}

// Blend the eight copied cells around `place`, measured in coarse cells from the centre of the
// first.
fn blend_corrections(place: vec3f) -> f32 {
    let at = flatten_3d(vec3u(place), surrounding);
    let up = surrounding.x;
    let far = surrounding.x * surrounding.y;
    return trilinear_f32(
        corrections[at],
        corrections[at + 1u],
        corrections[at + up],
        corrections[at + up + 1u],
        corrections[at + far],
        corrections[at + far + 1u],
        corrections[at + far + up],
        corrections[at + far + up + 1u],
        fract(place),
    );
}

// Update the block in shared memory, then return the pressure of this invocation's cells.
//
// Each invocation owns two cells that are neighbours along z. One has an even sum of coordinates
// and the other an odd sum. Updating them in turn keeps every invocation busy, and each update
// uses the newest pressure of all six neighbours.
fn relax_block(
    walls: texture_3d<f32>,
    outflow: texture_3d<f32>,
    settings: GasPressureSettings,
    corner: vec3i,
    index: u32,
    is_coarse: bool,
) -> GasPressureCells {
    let dims = textureDimensions(walls);
    let lane = unflatten_3d(index, vec3u(block, block, block / 2u));
    let first = vec3u(lane.xy, 2u * lane.z);

    // Work out once how much each neighbour and the outflow count. A cell inside a solid has no
    // open faces, so its pressure fades away.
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

    // This is `relax_poisson_3d` from Nibe with its fixed factors worked out above, except that the
    // pressure of a cell inside a solid fades instead of staying the same. Shifts are even, so a
    // cell has the same parity in its block and in the grid.
    let parity = (first.x + first.y) % 2u;
    for (var half = 0u; half < 2u * settings.sweeps; half++) {
        let i = (parity + half) % 2u;
        if !is_fixed[i] {
            let at = flatten_3d(first + vec3u(1u, 1u, 1u + i), padded);
            let low = vec3f(nearby[at - 1u], nearby[at - padded.x], nearby[at - padded.x * padded.y]);
            let high = vec3f(nearby[at + 1u], nearby[at + padded.x], nearby[at + padded.x * padded.y]);
            let solved = dot(low_share[i], low) + dot(high_share[i], high) - change[i];
            nearby[at] = (1.0 - settings.relaxation) * nearby[at] + solved;
        }
        workgroupBarrier();
    }

    let cell = corner + vec3i(first);
    let at = flatten_3d(first + 1u, padded);
    return GasPressureCells(
        cell,
        vec2f(nearby[at], nearby[at + padded.x * padded.y]),
        vec2(is_within(cell, dims), is_within(cell + vec3i(0, 0, 1), dims)),
    );
}

// Return the flow out of a cell that its pressure doesn't balance, in cell volumes per second.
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

//! Measure rotation and balance the air entering and leaving each smoke or mist cell.
//!
//! Run `measure_spin` and `measure_swirl` after moving the gas and `measure_outflow` after applying
//! forces. Then update the pressure with a few `relax_blocks` passes and finish with one `release`
//! pass. See `demo/gas_grid.js` for the full sequence.
//!
//! Use equally sized textures and keep the pressure between steps.
//!
//! ### Blocks
//!
//! `relax_blocks` splits the grid into blocks of 8 × 8 × 8 cells. Each workgroup updates its own
//! block several times, while the pressure around the block stays as it was. Move the blocks by
//! half their width in every second pass, so that no cell always lies at an edge.
//!
//! ### Coarse grid
//!
//! Blocks need many passes to carry pressure across a large grid, for example after an explosion.
//! To speed that up:
//!
//! 1. `gather_error` adds up the flow that is left in a grid with a quarter of the cells along each
//!    axis.
//! 2. `relax_coarse` finds the pressure that balances it, in an even number of passes.
//! 3. `correct_blocks` adds that pressure to the fine grid, then works like `relax_blocks`.

import gale_gpu::solvers::gas::{gas_release, gas_velocity};
import nibe_gpu::diff::stencil::{central_curl_3d, face_divergence_3d, face_gradient_3d};
import nibe_gpu::math::interpolation::trilinear_f32;
import nibe_gpu::memory::index::{flatten_3d, unflatten_3d};
import package::gas_grid::{is_outer, step_along, swirl_at, touches_inside};

// Positive cell width in metres. Match the width used to move the gas. `relax_coarse` needs
// `coarse_width` times as much.
override spacing = 1.0;

// Leave swirls weaker than this many inverse seconds alone. See `swirl_at`.
override weakest_swirl = 0.0;

// Number of cells to move the blocks towards the origin. Use 0 and 4 in turn.
override shift: u32 = 0;

// Number of times that a pass updates every cell of a block.
override sweeps: u32 = 4;

// Between 1 and 2. Values above 1 go further with each update and usually need fewer passes.
override relaxation = 1.5;

// Interpolate linearly and clamp samples at the texture edges.
@group(0) @binding(1) var smooth_sampler: sampler;
// Signed air speeds in m/s across the low x, y and z faces, in that order.
@group(0) @binding(2) var velocity: texture_3d<f32>;
// RGB gives the open fraction of the low x, y and z faces. A solid wall gives 0 and a
// fully open face gives 1. Alpha gives the gas expansion rate in cell volumes per second.
// Set it to zero for smoke and mist.
@group(0) @binding(5) var walls: texture_3d<f32>;
// Net flow out of the cell minus the flow needed for expansion, in cell volumes per
// second. A negative value means air is building up in the cell.
@group(0) @binding(6) var outflow: texture_3d<f32>;
@group(0) @binding(7) var pressure: texture_3d<f32>;
// Pressure to add from the coarse grid.
@group(0) @binding(9) var correction: texture_3d<f32>;

@group(0) @binding(8) var velocity_out: texture_storage_3d<rgba16float, write>;
// RGB stores the curl vector, which points along the axis of rotation. Alpha stores its
// length in inverse seconds.
@group(0) @binding(11) var spin_out: texture_storage_3d<rgba16float, write>;
// The result of `measure_spin`, and the push in m/s² that `measure_swirl` finds from it.
@group(0) @binding(4) var spin: texture_3d<f32>;
@group(0) @binding(15) var swirl_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(12) var outflow_out: texture_storage_3d<r32float, write>;
@group(0) @binding(13) var pressure_out: texture_storage_3d<r32float, write>;
@group(0) @binding(14) var walls_out: texture_storage_3d<rgba16float, write>;

// Gas density in red.
@group(0) @binding(3) var gas: texture_3d<f32>;
// 1 for blocks with gas in or near them, 0 for the rest.
@group(0) @binding(10) var cover_out: texture_storage_3d<rgba8unorm, write>;
// Cells along each side of a block in `cover_out`. Match `COVER_WIDTH` in `demo/gas_grid.js`.
const cover_width = 4u;
// Extra cells to search around each block, from 0 to 6, for shaders that draw gas away from its
// own cell.
override cover_margin: u32 = 0;
// Lowest density that the drawing shaders show.
override least_gas = 0.002;

// Find how the air turns around each cell centre from the six neighbouring velocities.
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
        vec3f(spacing),
    );
    textureStore(spin_out, cell, vec4f(curl, length(curl)));
}

// Find the push that strengthens the swirls at each cell centre. Doing this once per cell saves
// `push_gas` from repeating it for every face.
@compute @workgroup_size(4, 4, 4)
fn measure_swirl(@builtin(global_invocation_id) cell: vec3u) {
    textureStore(swirl_out, cell, vec4f(swirl_at(spin, cell, spacing, weakest_swirl), 0.0));
}

// Find how much flow the pressure needs to correct in each inner cell. Subtract incoming
// flow from outgoing flow, then subtract expansion so the gas still has room to grow.
@compute @workgroup_size(4, 4, 4)
fn measure_outflow(@builtin(global_invocation_id) cell: vec3u) {
    if is_outer(cell, textureDimensions(velocity)) {
        return;
    }
    let high = vec3f(
        textureLoad(velocity, cell + step_along(0), 0).x,
        textureLoad(velocity, cell + step_along(1), 0).y,
        textureLoad(velocity, cell + step_along(2), 0).z,
    );
    let net = face_divergence_3d(textureLoad(velocity, cell, 0).xyz, high, vec3f(spacing));
    let swelling = textureLoad(walls, cell, 0).w;
    textureStore(outflow_out, cell, vec4f(net - swelling, 0.0, 0.0, 0.0));
}

// Cells along each side of a block, without and with one layer of neighbours.
const block = 8u;
const padded = vec3u(block + 2u);
const padded_count = padded.x * padded.y * padded.z;
const block_lanes = 256u;

// Pressure in the block and in the layer around it.
var<workgroup> nearby: array<f32, padded_count>;

// Return the first cell of a block. It lies outside the grid where a shifted block sticks out.
fn block_corner(group: vec3u) -> vec3i {
    return vec3i(group * block) - vec3i(i32(shift));
}

fn is_within(cell: vec3i, dims: vec3u) -> bool {
    return all(cell >= vec3i(0)) && all(cell < vec3i(dims));
}

// Update the pressure. Dispatch enough workgroups to cover the grid plus `shift` cells along each
// axis.
@compute @workgroup_size(8, 8, 4)
fn relax_blocks(
    @builtin(workgroup_id) group: vec3u,
    @builtin(local_invocation_id) lane: vec3u,
    @builtin(local_invocation_index) index: u32,
) {
    load_block(block_corner(group), index);
    relax_block(block_corner(group), lane, false);
}

// Update the pressure in the coarse grid. Dispatch like `relax_blocks`.
@compute @workgroup_size(8, 8, 4)
fn relax_coarse(
    @builtin(workgroup_id) group: vec3u,
    @builtin(local_invocation_id) lane: vec3u,
    @builtin(local_invocation_index) index: u32,
) {
    load_block(block_corner(group), index);
    relax_block(block_corner(group), lane, true);
}

// Copy the pressure in and around the block. Pressure outside the grid is zero.
fn load_block(corner: vec3i, index: u32) {
    let dims = textureDimensions(pressure);
    for (var i = index; i < padded_count; i += block_lanes) {
        let cell = corner + vec3i(unflatten_3d(i, padded)) - 1;
        nearby[i] = select(0.0, textureLoad(pressure, cell, 0).x, is_within(cell, dims));
    }
}

// Fine cells along each side of a coarse cell. Match `COARSE_WIDTH` in `demo/gas_grid.js`.
const coarse_width = 4u;

// Coarse cells whose centres surround a block.
const surrounding = vec3u(block / coarse_width + 2u);
const surrounding_count = surrounding.x * surrounding.y * surrounding.z;
var<workgroup> corrections: array<f32, surrounding_count>;

// Add the coarse pressure to the fine grid, then update it. Dispatch like `relax_blocks`.
@compute @workgroup_size(8, 8, 4)
fn correct_blocks(
    @builtin(workgroup_id) group: vec3u,
    @builtin(local_invocation_id) lane: vec3u,
    @builtin(local_invocation_index) index: u32,
) {
    // Copy the coarse cells once per block. Repeat the outermost ones beyond the grid.
    let corner = block_corner(group);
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
        if is_within(cell, dims) && !is_outer(vec3u(cell), dims) {
            let place = (vec3f(cell) + 0.5) / f32(coarse_width) - 0.5 - vec3f(low);
            nearby[i] = textureLoad(pressure, cell, 0).x + blend_corrections(place);
        }
    }
    relax_block(corner, lane, false);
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

// Update the block in shared memory, then store its pressure.
//
// Each invocation owns two cells that are neighbours along z. One has an even sum of coordinates
// and the other an odd sum. Updating them in turn keeps every invocation busy, and each update
// uses the newest pressure of all six neighbours.
fn relax_block(corner: vec3i, lane: vec3u, is_coarse: bool) {
    let dims = textureDimensions(walls);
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
        is_fixed[i] |= select(is_outer(vec3u(cell), dims), any(vec3u(cell) + 1u == dims), is_coarse);
        if is_fixed[i] {
            continue;
        }
        let low_open = textureLoad(walls, cell, 0).xyz;
        var high_open: vec3f;
        for (var axis = 0u; axis < 3u; axis++) {
            high_open[axis] = textureLoad(walls, vec3u(cell) + step_along(axis), 0)[axis];
        }
        let total = dot(low_open + high_open, vec3f(1.0));
        let scale = select(relaxation / total, 0.0, total == 0.0);
        low_share[i] = scale * low_open;
        high_share[i] = scale * high_open;
        change[i] = scale * spacing * spacing * textureLoad(outflow, cell, 0).x;
    }
    workgroupBarrier();

    // This is `relax_poisson_3d` from Nibe with its fixed factors worked out above. Shifts are
    // even, so a cell has the same parity in its block and in the grid.
    let parity = (first.x + first.y) % 2u;
    for (var half = 0u; half < 2u * sweeps; half++) {
        let i = (parity + half) % 2u;
        if !is_fixed[i] {
            let at = flatten_3d(first + vec3u(1u, 1u, 1u + i), padded);
            let low = vec3f(nearby[at - 1u], nearby[at - padded.x], nearby[at - padded.x * padded.y]);
            let high = vec3f(nearby[at + 1u], nearby[at + padded.x], nearby[at + padded.x * padded.y]);
            let solved = dot(low_share[i], low) + dot(high_share[i], high) - change[i];
            nearby[at] = (1.0 - relaxation) * nearby[at] + solved;
        }
        workgroupBarrier();
    }

    for (var i = 0u; i < 2u; i++) {
        let cell = corner + vec3i(first) + vec3i(0, 0, i32(i));
        if is_within(cell, dims) {
            let at = flatten_3d(first + vec3u(1u, 1u, 1u + i), padded);
            textureStore(pressure_out, cell, vec4f(nearby[at], 0.0, 0.0, 0.0));
        }
    }
}

// The centre of an outermost coarse cell is about 1.5 fine cells away from the outside air, not
// `coarse_width`. Its outer face therefore counts for that many times more. Without this, the
// coarse pressure overshoots there and can grow with every step.
const edge_factor = f32(coarse_width) / 1.5;

const gathered_count = coarse_width * coarse_width * coarse_width;
// Averages of the open fraction in the first three components and of the outflow in the last.
var<workgroup> gathered: array<vec4f, gathered_count>;

// Average the flow that the pressure doesn't balance yet over each coarse cell, and the openings
// over its low faces. Clear the coarse pressure. Dispatch one workgroup per coarse cell, plus one
// more along each axis for the openings on the far side.
@compute @workgroup_size(coarse_width, coarse_width, coarse_width)
fn gather_error(
    @builtin(workgroup_id) group: vec3u,
    @builtin(local_invocation_id) lane: vec3u,
    @builtin(local_invocation_index) index: u32,
) {
    let dims = textureDimensions(pressure);
    let cell = group * coarse_width + lane;
    var part = vec4f(0.0);
    if all(cell < dims) && !is_outer(cell, dims) {
        part.w = error_at(cell) / f32(gathered_count);
    }

    // Outside air touches the outermost inner cells, so read those faces at the edges.
    for (var axis = 0u; axis < 3u; axis++) {
        if lane[axis] != 0u {
            continue;
        }
        var face = cell;
        face[axis] = clamp(face[axis], 1u, dims[axis] - 2u);
        if touches_inside(face, dims)[axis] {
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
        textureStore(walls_out, group, vec4f(part.xyz, 0.0));
        textureStore(outflow_out, group, vec4f(part.w, 0.0, 0.0, 0.0));
        textureStore(pressure_out, group, vec4f(0.0));
    }
}

// Return the flow out of a cell that its pressure doesn't balance, in cell volumes per second.
fn error_at(cell: vec3u) -> f32 {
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

// Blocks along each side of a workgroup in `cover_gas`, and samples along each side of a block.
const cover_group = 4u;
const samples_per_block = cover_width / 2u;
// Largest number of samples along each axis, with a margin of 6 cells.
const most_samples = cover_group * samples_per_block + 6u;
// One row of samples along x per element, with one bit per sample.
var<workgroup> gas_rows: array<atomic<u32>, most_samples * most_samples>;

// Mark the blocks of `cover_width` cells per axis that hold gas, or have some within
// `cover_margin` cells. Run this once per frame before drawing. The drawing shaders skip the rest
// with `empty_ahead`.
@compute @workgroup_size(cover_group, cover_group, cover_group)
fn cover_gas(
    @builtin(workgroup_id) group: vec3u,
    @builtin(local_invocation_id) local: vec3u,
    @builtin(local_invocation_index) lane: u32,
) {
    // Sample where eight cells meet to read their average at once. One cell with enough gas makes
    // the average at least an eighth of that. Neighbouring blocks share most of their samples, so
    // take each one once and note the result as a bit.
    let size = vec3f(textureDimensions(gas));
    let first = vec3f(group * cover_group * cover_width) - f32(cover_margin) + 1.0;
    let side = cover_group * samples_per_block + cover_margin;
    for (var i = lane; i < side * side * side; i += cover_group * cover_group * cover_group) {
        let step = vec3u(i, i / side, i / (side * side)) % side;
        let average = textureSampleLevel(gas, smooth_sampler, (first + 2.0 * vec3f(step)) / size, 0.0).x;
        if average >= 0.125 * least_gas {
            atomicOr(&gas_rows[step.z * most_samples + step.y], 1u << step.x);
        }
    }
    workgroupBarrier();

    // Look for gas in the block and its margin.
    let near = samples_per_block + cover_margin;
    let corner = local * samples_per_block;
    var found = 0u;
    for (var i = 0u; i < near * near; i++) {
        let row = corner.yz + vec2u(i % near, i / near);
        found |= atomicLoad(&gas_rows[row.y * most_samples + row.x]);
    }
    found = extractBits(found, corner.x, near);
    textureStore(cover_out, group * cover_group + local, vec4f(select(0.0, 1.0, found != 0u)));
}

// Use the pressure difference across each face to adjust the air speed through its open
// portion.
@compute @workgroup_size(4, 4, 4)
fn release(@builtin(global_invocation_id) cell: vec3u) {
    var air = textureLoad(velocity, cell, 0).xyz;
    if any(touches_inside(cell, textureDimensions(velocity))) {
        let below = vec3u(max(vec3i(cell) - 1, vec3i(0)));
        let low = vec3f(
            textureLoad(pressure, vec3u(below.x, cell.yz), 0).x,
            textureLoad(pressure, vec3u(cell.x, below.y, cell.z), 0).x,
            textureLoad(pressure, vec3u(cell.xy, below.z), 0).x,
        );
        let gradient = face_gradient_3d(textureLoad(pressure, cell, 0).x, low, vec3f(spacing));
        air = gas_release(air, gradient, textureLoad(walls, cell, 0).xyz);
    }
    textureStore(velocity_out, cell, vec4f(air, 0.0));
}

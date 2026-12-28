//! Benchmark one update of a square water grid with a ball partly submerged at its centre.

import gale_gpu::dynamics::rest::{rest_asleep, rest_awake};
import gale_gpu::effects::ripples::{
    RippleCell,
    RippleMaterial,
    ripple_filled,
    ripple_pack,
    ripple_packed_height,
    ripple_step,
    ripple_unpack
};
import nibe_gpu::memory::index::flatten_2d;
import nibe_gpu::sdf::primitives::sdf_sphere;
import package::benchmark_tiles::{keep_awake, tile_around};

/// Settings shared by the water and sand benchmarks. Match this layout in `demo/benchmark.js`.
public struct BenchmarkGrid {
    /// Ball centre in metres. The grid starts at x = 0 and z = 0. The undisturbed surface
    /// is at y = 0.
    ball: vec3f,
    /// Number of cells along each side.
    size: u32,
    /// Seconds per step.
    dt: f32,
}

@group(0) @binding(0) var<uniform> grid: BenchmarkGrid;
// Cells from `ripple_pack`.
@group(0) @binding(1) var<storage> old_cells: array<vec2u>;
@group(0) @binding(2) var<storage, read_write> new_cells: array<vec2u>;

const spacing = 0.025;
const depth = 0.25;
const ball_radius = 0.3;
const water = RippleMaterial(1.6, 0.5);

fn height(cell: vec2u) -> f32 {
    return ripple_packed_height(old_cells[flatten_2d(cell, vec2u(grid.size))]);
}

// The state of each tile from `check_tiles` in `benchmark_tiles`.
@group(0) @binding(4) var<storage> phases: array<u32>;

// Slowest movement in metres per second and smallest height in metres that keep a tile awake.
const least_speed = 0.002;
const least_height = 0.0002;

@compute @workgroup_size(8, 8)
fn step_water(@builtin(global_invocation_id) id: vec3u) {
    if all(id.xy < vec2u(grid.size)) {
        new_cells[flatten_2d(id.xy, vec2u(grid.size))] = ripple_pack(update_cell(id.xy));
    }
}

// Update one cell unless its tile rests. A wave that reaches a tile wakes it. The ball lies
// still, so it wakes nothing.
@compute @workgroup_size(8, 8)
fn step_water_tiles(@builtin(global_invocation_id) id: vec3u) {
    let tile = tile_around(id.xy, grid.size);
    let phase = phases[tile];
    if phase == rest_asleep || any(id.xy >= vec2u(grid.size)) {
        return;
    }
    let index = flatten_2d(id.xy, vec2u(grid.size));
    if phase != rest_awake {
        new_cells[index] = ripple_pack(RippleCell(0.0, 0.0, ripple_unpack(old_cells[index]).filled));
        return;
    }
    let cell = update_cell(id.xy);
    new_cells[index] = ripple_pack(cell);
    if abs(cell.velocity) > least_speed || abs(cell.height) > least_height {
        keep_awake(tile);
    }
}

// Return one cell after a step. Waves reflect off the edges.
fn update_cell(id: vec2u) -> RippleCell {
    let low = select(id - 1u, id, id == vec2u(0u));
    let high = min(id + 1u, vec2u(grid.size - 1u));
    let column = vec3f((f32(id.x) + 0.5) * spacing, -0.5 * depth, (f32(id.y) + 0.5) * spacing);
    let filled = ripple_filled(sdf_sphere(column - grid.ball, ball_radius), depth, depth);
    return ripple_step(
        ripple_unpack(old_cells[flatten_2d(id, vec2u(grid.size))]),
        vec2f(height(vec2u(low.x, id.y)), height(vec2u(high.x, id.y))),
        vec2f(height(vec2u(id.x, low.y)), height(vec2u(id.x, high.y))),
        filled,
        spacing,
        water,
        grid.dt,
    );
}

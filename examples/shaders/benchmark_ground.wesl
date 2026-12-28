//! Benchmark a ball pressing into sand on a square grid. Each update runs `press_ground`
//! once and `spread_ground` twice.

import gale_gpu::dynamics::rest::{rest_asleep, rest_awake};
import gale_gpu::effects::soft_ground::{
    GroundCell,
    GroundMaterial,
    ground_open,
    ground_pack,
    ground_press,
    ground_refill,
    ground_slump,
    ground_spread,
    ground_unpack
};
import nibe_gpu::geom::sphere::sphere_ray_interval;
import nibe_gpu::memory::index::flatten_2d;
import package::benchmark_tiles::{keep_awake, tile_around, tile_visited, visit_interval};
import package::benchmark_water::BenchmarkGrid;

@group(0) @binding(0) var<uniform> grid: BenchmarkGrid;
// Cells from `ground_pack`.
@group(0) @binding(1) var<storage> old_cells: array<array<u32, 3>>;
@group(0) @binding(2) var<storage, read_write> new_cells: array<array<u32, 3>>;

const spacing = 0.025;
const ball_radius = 0.3;
const sand = GroundMaterial(0.2, 0.3, 0.65, 10.0);

// Treat the edge of the grid as a wall.
fn neighbour(cell: vec2i, offset: vec2i) -> GroundCell {
    let other = clamp(cell + offset, vec2i(0), vec2i(i32(grid.size) - 1));
    return load_cell(vec2u(select(cell, other, all(other == cell + offset))));
}

fn load_cell(id: vec2u) -> GroundCell {
    return ground_unpack(old_cells[flatten_2d(id, vec2u(grid.size))]);
}

fn store_cell(id: vec2u, cell: GroundCell) {
    new_cells[flatten_2d(id, vec2u(grid.size))] = ground_pack(cell);
}

fn underside(cell: vec2i) -> f32 {
    let bottom = vec3f((f32(cell.x) + 0.5) * spacing, -sand.depth, (f32(cell.y) + 0.5) * spacing);
    let hit = sphere_ray_interval(grid.ball, ball_radius, bottom, vec3f(0.0, 1.0, 0.0), 0.0, sand.depth + 0.5);
    return select(ground_open, bottom.y + hit.x, hit.x <= hit.y);
}

// The state of each tile from `check_tiles` in `benchmark_tiles`.
@group(0) @binding(4) var<storage> phases: array<u32>;

// Slowest movement in metres per second and thinnest loose layer in metres that keep a tile
// awake.
const least_speed = 0.002;
const least_loose = 0.0001;

// How fast marks fade, per second. Fading this slowly in every step is too fine for the `pressed`
// height of packed cells. That doesn't change the timing. In a game, fade marks once per second.
const fading = 0.01;

@compute @workgroup_size(8, 8)
fn press_ground(@builtin(global_invocation_id) id: vec3u) {
    if all(id.xy < vec2u(grid.size)) {
        store_cell(id.xy, pressed(ground_refill(slid(id.xy), fading, grid.dt), id.xy));
    }
}

// Let some loose sand settle. The rest can travel at most one cell per pass.
@compute @workgroup_size(8, 8)
fn spread_ground(@builtin(global_invocation_id) id: vec3u) {
    if all(id.xy < vec2u(grid.size)) {
        store_cell(id.xy, spread(id.xy));
    }
}

// Update one cell unless its tile rests. In a resting tile, only let old marks fade now and then.
// The sand counts as moving while it slides or while loose sand is on its way.
@compute @workgroup_size(8, 8)
fn press_ground_tiles(@builtin(global_invocation_id) id: vec3u) {
    let tile = tile_around(id.xy, grid.size);
    let phase = phases[tile];
    if phase == rest_asleep || any(id.xy >= vec2u(grid.size)) {
        return;
    }
    let old = load_cell(id.xy);
    if phase != rest_awake {
        let skipped = select(0u, visit_interval, phase == tile_visited);
        store_cell(id.xy, ground_refill(old, fading, f32(skipped) * grid.dt));
        return;
    }
    let cell = slid(id.xy);
    if abs(cell.height - old.height) > least_speed * grid.dt || old.loose > least_loose {
        keep_awake(tile);
    }
    store_cell(id.xy, pressed(ground_refill(cell, fading, grid.dt), id.xy));
}

@compute @workgroup_size(8, 8)
fn spread_ground_tiles(@builtin(global_invocation_id) id: vec3u) {
    let phase = phases[tile_around(id.xy, grid.size)];
    if phase == rest_asleep || any(id.xy >= vec2u(grid.size)) {
        return;
    }
    let index = flatten_2d(id.xy, vec2u(grid.size));
    if phase != rest_awake {
        new_cells[index] = old_cells[index];
        return;
    }
    store_cell(id.xy, spread(id.xy));
}

fn pressed(cell: GroundCell, id: vec2u) -> GroundCell {
    return ground_press(cell, underside(vec2i(id)), sand);
}

// Return the cell after sand slides down steep slopes.
fn slid(id: vec2u) -> GroundCell {
    let p = vec2i(id);
    let a = neighbour(p, vec2i(-1, 0));
    let b = neighbour(p, vec2i(1, 0));
    let c = neighbour(p, vec2i(0, -1));
    let d = neighbour(p, vec2i(0, 1));
    let e = neighbour(p, vec2i(-1, -1));
    let f = neighbour(p, vec2i(1, -1));
    let g = neighbour(p, vec2i(-1, 1));
    let h = neighbour(p, vec2i(1, 1));
    return ground_slump(
        load_cell(id),
        vec4f(a.height, b.height, c.height, d.height),
        vec4f(a.ceiling, b.ceiling, c.ceiling, d.ceiling),
        vec4f(e.height, f.height, g.height, h.height),
        vec4f(e.ceiling, f.ceiling, g.ceiling, h.ceiling),
        spacing,
        sand,
        grid.dt,
    );
}

// Return the cell after one pass that moves loose sand outwards.
fn spread(id: vec2u) -> GroundCell {
    let p = vec2i(id);
    return ground_spread(
        load_cell(id),
        neighbour(p, vec2i(-1, 0)),
        neighbour(p, vec2i(1, 0)),
        neighbour(p, vec2i(0, -1)),
        neighbour(p, vec2i(0, 1)),
    );
}

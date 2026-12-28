//! Identify which tiles of 8 × 8 cells still need updates. Before each grid update, run
//! `count_step` to advance the counter, then `check_tiles` to decide which tiles can sleep.

import gale_gpu::dynamics::rest::rest_phase;
import nibe_gpu::memory::index::{flatten_2d, unflatten_2d};
import package::benchmark_water::BenchmarkGrid;

@group(0) @binding(0) var<uniform> grid: BenchmarkGrid;

/// Number of the current step, followed by the step in which each tile last moved.
@group(0) @binding(3) public var<storage, read_write> moved: array<atomic<u32>>;
// The phase of each tile, from `gale_gpu::dynamics::rest`.
@group(0) @binding(4) var<storage, read_write> phases: array<u32>;

// Number of still steps before a tile rests.
const patience = 60u;

/// Returns the index of the tile around `cell` in a grid with `size` cells along each side.
@must_use
public fn tile_around(cell: vec2u, size: u32) -> u32 {
    return flatten_2d(cell / 8u, vec2u((size + 7u) / 8u));
}

/// Records the current step as the last time this tile moved.
public fn keep_awake(tile: u32) {
    atomicStore(&moved[1u + tile], atomicLoad(&moved[0]));
}

// Advance the step counter on the GPU so the benchmark can run several updates per submission.
@compute @workgroup_size(1)
fn count_step() {
    atomicAdd(&moved[0], 1u);
}

// Use the most recent movement in this tile or its eight neighbours so waves can enter a sleeping
// tile.
@compute @workgroup_size(64)
fn check_tiles(@builtin(global_invocation_id) id: vec3u) {
    let tiles = vec2u((grid.size + 7u) / 8u);
    if id.x >= tiles.x * tiles.y {
        return;
    }
    let step = atomicLoad(&moved[0]);
    let own = unflatten_2d(id.x, tiles);
    var still = 0xffffffffu;
    let low = max(own, vec2u(1u)) - 1u;
    let high = min(own + 1u, tiles - 1u);
    for (var y = low.y; y <= high.y; y++) {
        for (var x = low.x; x <= high.x; x++) {
            still = min(still, step - atomicLoad(&moved[1u + flatten_2d(vec2u(x, y), tiles)]));
        }
    }
    phases[id.x] = rest_phase(step, step - still, patience);
}

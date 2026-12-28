//! Find out which 8 × 8 cell tiles of a square benchmark grid still move, so that the others can
//! be skipped. Run `count_step` and `check_tiles` before each update of the grid.

import gale_gpu::dynamics::rest::{rest_asleep, rest_awake, rest_phase};
import nibe_gpu::memory::index::{flatten_2d, unflatten_2d};
import package::benchmark_water::BenchmarkGrid;

@group(0) @binding(0) var<uniform> grid: BenchmarkGrid;

/// Number of the current step, followed by the step in which each tile last moved.
@group(0) @binding(3) public var<storage, read_write> moved: array<atomic<u32>>;
// The result for each tile: a phase from `gale_gpu::dynamics::rest` or `tile_visited`.
@group(0) @binding(4) var<storage, read_write> phases: array<u32>;

/// A tile that rests but has not been updated for `visit_interval` steps.
public const tile_visited = 3u;
/// Number of steps between two visits to a resting tile.
public const visit_interval = 64u;

// Number of still steps before a tile rests.
const patience = 60u;

/// Returns the index of the tile around `cell` in a grid with `size` cells along each side.
@must_use
public fn tile_around(cell: vec2u, size: u32) -> u32 {
    return flatten_2d(cell / 8u, vec2u((size + 7u) / 8u));
}

/// Notes that a tile moves in this step.
public fn keep_awake(tile: u32) {
    atomicMax(&moved[1u + tile], atomicLoad(&moved[0]));
}

// Count the steps. A real application would send the number from the CPU.
@compute @workgroup_size(1)
fn count_step() {
    atomicAdd(&moved[0], 1u);
}

// Keep a tile awake if it moved lately or lies next to a tile that moved in the last step.
@compute @workgroup_size(64)
fn check_tiles(@builtin(global_invocation_id) id: vec3u) {
    let tiles = vec2u((grid.size + 7u) / 8u);
    if id.x >= tiles.x * tiles.y {
        return;
    }
    let step = atomicLoad(&moved[0]);
    let own = unflatten_2d(id.x, tiles);
    var phase = rest_phase(step, atomicLoad(&moved[1u + id.x]), patience);
    let low = max(own, vec2u(1u)) - 1u;
    let high = min(own + 1u, tiles - 1u);
    for (var y = low.y; y <= high.y && phase != rest_awake; y++) {
        for (var x = low.x; x <= high.x; x++) {
            if step - atomicLoad(&moved[1u + flatten_2d(vec2u(x, y), tiles)]) == 1u {
                phase = rest_awake;
            }
        }
    }

    // Marks in sand fade too slowly to see, even while the tile rests. Take turns to visit every
    // resting tile once in `visit_interval` steps.
    if phase == rest_asleep && (step + id.x) % visit_interval == 0u {
        phase = tile_visited;
    }
    phases[id.x] = phase;
}

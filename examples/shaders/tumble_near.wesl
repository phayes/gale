//! Note which shapes are near each cell of the tumble demo's grid. Run this once per frame,
//! after uploading the shapes and before the grass, leaves and smoke look them up.

import gale_gpu::host::scene_grid::scene_grid_word;
import package::tumble_solids::{solid_grid, solids};

@group(0) @binding(0) var<storage, read_write> words: array<u32>;

@compute @workgroup_size(64)
fn note_solids(@builtin(global_invocation_id) id: vec3u) {
    if id.x < arrayLength(&words) {
        words[id.x] = scene_grid_word(&solids, solid_grid, id.x);
    }
}

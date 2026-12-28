//! Find nearby shapes without testing every shape at every point.
//!
//! Divide the scene into cells. Once per frame, mark the shapes that might come close to each cell.
//! Grass, leaves and smoke can then share this grid and check only nearby shapes.
//!
//! Try the grid with about five shapes or more. For fewer shapes,
//! `gale_gpu::host::scene::scene_nearest_3d` is just as fast and needs no setup pass. In a
//! benchmark with 64 shapes, the grid made grass and leaves three times as fast. The pass that lets
//! shapes push smoke ran seven times as fast.
//!
//! ### Fill the grid
//!
//! Allocate a storage buffer of `cells.x * cells.y * cells.z * words` four-byte values. Each cell
//! uses one bit per shape, with 32 bits in each word. After uploading the shapes, run this pass
//! once per frame before any effect reads the grid.
//!
//! ```wesl
//! import gale_gpu::host::scene::SceneSolids;
//! import gale_gpu::host::scene_grid::{SceneGrid, scene_grid_word};
//!
//! @group(0) @binding(0) var<storage, read> scene: SceneSolids;
//! @group(0) @binding(1) var<uniform> grid: SceneGrid;
//! @group(0) @binding(2) var<storage, read_write> near: array<u32>;
//!
//! @compute @workgroup_size(64)
//! fn note_shapes(@builtin(global_invocation_id) id: vec3u) {
//!     if id.x < arrayLength(&near) {
//!         near[id.x] = scene_grid_word(&scene, grid, id.x);
//!     }
//! }
//! ```
//!
//! ### Look up shapes
//!
//! ```wesl
//! import gale_gpu::collision::surface::{SurfaceSample_3d, surface_empty_3d};
//! import gale_gpu::host::scene::SceneSolids;
//! import gale_gpu::host::scene_grid::{SceneGrid, scene_grid_nearest_3d};
//!
//! @group(0) @binding(0) var<storage, read> scene: SceneSolids;
//! @group(0) @binding(1) var<uniform> grid: SceneGrid;
//! @group(0) @binding(2) var<storage, read> near: array<u32>;
//!
//! // Find the nearest shape within `grid.reach` of a leaf.
//! fn surface_at(leaf: vec3f) -> SurfaceSample_3d {
//!     return scene_grid_nearest_3d(&scene, grid, &near, leaf, 0.0, surface_empty_3d(grid.reach));
//! }
//! ```
//!
//! ### Choose the grid
//!
//! - Choose `spacing` close to the size of a typical shape. Smaller cells reduce the number of
//!   shapes to check but take longer to fill.
//! - Set `reach` to the greatest distance any effect needs to search. Include the largest leaf's
//!   contact radius. If you check grass only at the root, allow for the full blade length.
//! - Choose `corner` and `cells` to cover every effect. A lookup outside the grid checks the entire
//!   shape list.
//! - Divide the maximum shape count by 32 and round up to get `words`. Use at least 1. Every lookup
//!   checks any shapes beyond this capacity.
//!
//! These functions need the WGSL feature `unrestricted_pointer_parameters`.

import gale_gpu::collision::solid::{solid_comes_near_3d, solid_nearest_3d};
import gale_gpu::collision::surface::SurfaceSample_3d;
import gale_gpu::host::scene::SceneSolids;
import nibe_gpu::memory::index::{flatten_3d, unflatten_3d};

/// Position, dimensions and search range of the grid. Allow 48 bytes in a uniform buffer.
public struct SceneGrid {
    /// Corner of the grid with the lowest x, y and z, in scene coordinates.
    corner: vec3f,
    /// Length of a cell's sides, in length units. Must be positive.
    spacing: f32,
    /// Number of cells along x, y and z.
    cells: vec3u,
    /// Number of 32-bit words per cell, at least 1. Each word covers 32 shapes.
    words: u32,
    /// Distance in length units within which the grid must find every shape.
    reach: f32,
    /// Frame duration in seconds. Lookups can sample any time from the start to the end of this
    /// frame.
    seconds: f32,
}

/// Returns the 32 bits to store at word index `index`. Each set bit marks a shape that might come
/// within `grid.reach` of the cell during the frame.
@must_use
public fn scene_grid_word(scene: ptr<storage, SceneSolids>, grid: SceneGrid, index: u32) -> u32 {
    // Extend the search from the cell centre to its corners by adding half the diagonal. Allow
    // extra space for rounding on large grids and far from the origin.
    let cell = unflatten_3d(index / grid.words, grid.cells);
    let centre = grid.corner + grid.spacing * (vec3f(cell) + 0.5);
    let largest = length(grid.corner) + grid.spacing * length(vec3f(grid.cells));
    let reach = grid.reach + 0.8660255 * grid.spacing + 1e-6 * largest;

    let first = 32u * (index % grid.words);
    let count = min((*scene).count, arrayLength(&(*scene).solids));
    var bits = 0u;
    for (var i = first; i < min(first + 32u, count); i++) {
        if solid_comes_near_3d((*scene).solids[i], grid.seconds, centre, reach) {
            bits |= 1u << (i - first);
        }
    }
    return bits;
}

/// Returns the first word index for the cell containing `point`, or `scene_grid_outside` if the
/// point lies outside the grid.
///
/// If the grid covers every shape, you can skip collision tests inside a cell when all `grid.words`
/// words for that cell are zero.
@must_use
public fn scene_grid_first_word(grid: SceneGrid, point: vec3f) -> u32 {
    let place = (point - grid.corner) / grid.spacing;
    if any(place < vec3f(0.0)) || any(place >= vec3f(grid.cells)) {
        return scene_grid_outside;
    }
    return grid.words * flatten_3d(vec3u(place), grid.cells);
}

/// `scene_grid_first_word` returns this for a point outside the grid.
public const scene_grid_outside = 0xffffffffu;

/// Returns the closest surface among `initial` and the candidate shapes. The smallest signed
/// distance wins. Negative distances mean the point is inside a shape.
///
/// Pass the `near` buffer built by `scene_grid_word` for this `scene` and `grid`. Measure
/// `seconds_ago` backwards from the end of the frame, from 0 to `grid.seconds`.
///
/// Shapes beyond `grid.reach` may be missed. Use `gale_gpu::host::scene::scene_nearest_3d` if you
/// need the nearest surface at any distance.
@must_use
public fn scene_grid_nearest_3d(
    scene: ptr<storage, SceneSolids>,
    grid: SceneGrid,
    near: ptr<storage, array<u32>>,
    point: vec3f,
    seconds_ago: f32,
    initial: SurfaceSample_3d,
) -> SurfaceSample_3d {
    var nearest = initial;
    let start = scene_grid_first_word(grid, point);
    var rest = 0u;
    if start != scene_grid_outside {
        // Visit set bits in scene order so the earlier shape wins a tie.
        for (var word = 0u; word < grid.words; word++) {
            for (var bits = (*near)[start + word]; bits != 0u; bits &= bits - 1u) {
                let i = 32u * word + firstTrailingBit(bits);
                nearest = solid_nearest_3d((*scene).solids[i], point, seconds_ago, nearest);
            }
        }
        rest = 32u * grid.words;
    }

    // Check the shapes that the grid doesn't cover.
    let count = min((*scene).count, arrayLength(&(*scene).solids));
    for (var i = rest; i < count; i++) {
        nearest = solid_nearest_3d((*scene).solids[i], point, seconds_ago, nearest);
    }
    return nearest;
}

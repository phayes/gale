//! Find the few moving shapes near a point without checking the whole list.
//!
//! Divide the part of the scene where your effects are into large cells. Once per frame, note
//! for every cell which shapes come near it. All effects can then share these notes and check
//! only the shapes of their own cell.
//!
//! This pays off from about five shapes. With fewer, `gale_gpu::host::scene::scene_nearest_3d`
//! is as fast and needs no extra pass. In a benchmark with 64 shapes, grass and leaves ran three
//! times as fast with the grid, and the part of the smoke that shapes push seven times.
//!
//! ### Fill the grid
//!
//! The notes are a buffer of bits, one per shape and cell. Allocate
//! `cells.x * cells.y * cells.z * words` values of 4 bytes, where each word covers 32 shapes.
//! Run this pass once per frame, after uploading the shapes and before the effects.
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
//! - **`spacing`:** about the size of your shapes. Smaller cells hold fewer shapes but take
//!   longer to fill.
//! - **`reach`:** the largest distance at which any effect needs to know about a shape, such as
//!   the contact radius of the largest leaf. Grass also needs the length of a blade if it looks
//!   up its root only.
//! - **`corner` and `cells`:** cover all effects that use the grid. Points outside still get the
//!   right answer, but have to check the whole list.
//! - **`words`:** the largest number of shapes divided by 32, rounded up. Shapes beyond that are
//!   checked everywhere.
//!
//! These functions need the WGSL feature `unrestricted_pointer_parameters`.

import gale_gpu::collision::solid::{solid_comes_near_3d, solid_nearest_3d};
import gale_gpu::collision::surface::SurfaceSample_3d;
import gale_gpu::host::scene::SceneSolids;
import nibe_gpu::memory::index::{flatten_3d, unflatten_3d};

/// Where the grid lies and what it notes. It takes 48 bytes in a uniform buffer.
public struct SceneGrid {
    /// Corner of the grid with the lowest x, y and z, in scene coordinates.
    corner: vec3f,
    /// Length of a cell's sides, in length units. Must be positive.
    spacing: f32,
    /// Number of cells along x, y and z.
    cells: vec3u,
    /// Number of 32-bit words per cell. Each holds 32 shapes. Must be at least 1.
    words: u32,
    /// Largest distance to a shape that a lookup can find, in length units.
    reach: f32,
    /// Length of a frame in seconds. Lookups can then pass any `seconds_ago` from 0 to this.
    seconds: f32,
}

/// Returns the word to store at position `index` of the buffer of bits. The word covers 32
/// shapes for one cell.
@must_use
public fn scene_grid_word(scene: ptr<storage, SceneSolids>, grid: SceneGrid, index: u32) -> u32 {
    // Any point of the cell lies within half its diagonal from the centre. Allow for rounding, which
    // grows with the size of the grid and the distance of its corner from the origin.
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

/// Returns the position in the buffer of bits of the first word for the cell around `point`.
/// Points outside the grid return `scene_grid_outside`.
///
/// Read the words yourself to learn whether any shape is near, for example to skip contact where
/// all of them are zero. This only holds if the words cover every shape in the list.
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

/// Returns the surface with the smallest signed distance to `point`, comparing `initial` with
/// the active shapes in `scene`. The result is the same as from
/// `gale_gpu::host::scene::scene_nearest_3d`, except that shapes further away than `grid.reach`
/// can be missed.
///
/// `near` holds the words from `scene_grid_word` for the same `scene` and `grid`.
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
        // Go through the noted shapes from the lowest bit up, which is their order in the list.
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

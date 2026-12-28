//! Share one buffer of moving shapes across all your effects.
//!
//! Upload the shapes once per frame. For example, grass, leaves and smoke can all react to
//! the player and nearby crates. Call `scene_nearest_3d` wherever an effect needs the
//! nearest surface.
//!
//! ```wesl
//! import gale_gpu::collision::surface::SurfaceSample_3d;
//! import gale_gpu::host::scene::{SceneSolids, scene_nearest_3d};
//!
//! // Choose any group and binding.
//! @group(0) @binding(3) var<storage, read> scene: SceneSolids;
//!
//! // Find the nearest surface among the ground at y = 0 and every shape in the list.
//! fn surface_at(point: vec3f) -> SurfaceSample_3d {
//!     let ground = SurfaceSample_3d(point.y, vec3f(0.0, 1.0, 0.0), vec3f(0.0));
//!     return scene_nearest_3d(&scene, point, 0.0, ground);
//! }
//! ```
//!
//! ### Fill the buffer
//!
//! In Rust, build the list with `SceneSolids` from the `gale_host` crate. Copy its bytes to
//! your storage buffer.
//!
//! In other languages, write the shape count as a `u32` at byte 0. Start the first shape at
//! byte 16 and allow 80 bytes per shape. Reserve at least 96 bytes even for an empty list.
//!
//! To shorten the list, update just the count. The shader ignores any remaining shapes.
//!
//! ### Browsers and wgpu
//!
//! `scene_nearest_3d` takes a pointer to a storage buffer. This requires the WGSL feature
//! `unrestricted_pointer_parameters`. If your compiler lacks it, keep the buffer and loop
//! over the shapes in your shader.
//!
//! ```wesl
//! import gale_gpu::collision::solid::solid_nearest_3d;
//! import gale_gpu::collision::surface::SurfaceSample_3d;
//! import gale_gpu::host::scene::SceneSolids;
//!
//! @group(0) @binding(3) var<storage, read> scene: SceneSolids;
//!
//! fn surface_at(point: vec3f) -> SurfaceSample_3d {
//!     var nearest = SurfaceSample_3d(point.y, vec3f(0.0, 1.0, 0.0), vec3f(0.0));
//!     for (var i = 0u; i < min(scene.count, arrayLength(&scene.solids)); i++) {
//!         nearest = solid_nearest_3d(scene.solids[i], point, 0.0, nearest);
//!     }
//!     return nearest;
//! }
//! ```
//!
//! ### Save time
//!
//! Each call checks every shape in the list. You can reduce the work per call in two ways.
//!
//! - Upload only shapes close enough to affect the simulation.
//! - Limit the search distance. For grass or particles, start with
//!   `surface_empty_3d(2.0 * radius)`, where `radius` is the contact radius. This skips
//!   detailed checks for distant shapes. In a benchmark with 16 shapes, it halved the time
//!   for grass.
//!
//! ### Limits
//!
//! Each call returns just one surface. An object squeezed between two shapes reacts to only
//! one of them per call.

import gale_gpu::collision::solid::{Solid_3d, solid_nearest_3d};
import gale_gpu::collision::surface::SurfaceSample_3d;

/// A storage buffer with a shape count followed by the moving shapes.
public struct SceneSolids {
    /// Number of active shapes. If the count is too large, the shader uses as many shapes as
    /// fit in the buffer.
    count: u32,
    /// Shapes start at byte 16 and occupy 80 bytes each. Only the first `count` are active.
    solids: array<Solid_3d>,
}

/// Returns the surface with the smallest signed distance to `point`, comparing `initial`
/// with every active shape in `scene`. Give `point` in scene coordinates, in length units.
///
/// Use the ground or another surface sampled at the same `point` as `initial`. If there is
/// none, use `gale_gpu::collision::surface::surface_empty_3d`. An empty list returns
/// `initial` unchanged.
///
/// Inside several shapes, the deepest overlap wins. Equal distances favour `initial` first,
/// then the earliest shape in the list.
///
/// Set `seconds_ago` to zero to use the uploaded shapes as they are. For several steps per
/// frame, pass the seconds remaining between the end of the step and the end of the frame.
/// The limits of `gale_gpu::collision::solid::solid_at_3d` apply.
@must_use
public fn scene_nearest_3d(
    scene: ptr<storage, SceneSolids>,
    point: vec3f,
    seconds_ago: f32,
    initial: SurfaceSample_3d,
) -> SurfaceSample_3d {
    var nearest = initial;
    let count = min((*scene).count, arrayLength(&(*scene).solids));
    for (var i = 0u; i < count; i++) {
        nearest = solid_nearest_3d((*scene).solids[i], point, seconds_ago, nearest);
    }
    return nearest;
}

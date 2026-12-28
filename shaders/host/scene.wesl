//! Share one list of moving shapes between your game and every effect.
//!
//! Each frame, upload the shapes that effects should react to, such as the player and the
//! crates they knock over. Then ask `scene_nearest_3d` for the nearest one wherever an effect
//! needs a surface. Grass, leaves and smoke can all use the same buffer.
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
//! From Rust, build the list with `SceneSolids` in the `gale_host` crate and write the bytes it
//! returns to your buffer. From another language, write the number of shapes as a `u32` at byte
//! 0 and the first shape at byte 16. Each shape takes up 80 bytes. The buffer must hold at
//! least 96 bytes, even with no shapes in it.
//!
//! You can keep a large buffer and change only the count. Shapes beyond the count are ignored.
//!
//! ### Browsers and wgpu
//!
//! `scene_nearest_3d` takes a pointer to a storage buffer. This needs the WGSL language feature
//! `unrestricted_pointer_parameters`. Without it, use the same buffer and write the loop in
//! your own shader:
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
//! Every call goes through the whole list, so the cost grows with the number of shapes. Two
//! things keep it low:
//!
//! - Send only shapes near something that reacts.
//! - Start with a surface no farther away than you care about. For grass or particles, pass
//!   `surface_empty_3d(2.0 * radius)`, where `radius` is the contact radius. Shapes beyond that
//!   distance are skipped early. In Gale's demo with 16 shapes, this halved the time for grass.
//!
//! ### Limits
//!
//! - Only the nearest surface counts. An object squeezed between two shapes reacts to one of them.

import gale_gpu::collision::solid::{Solid_3d, solid_nearest_3d};
import gale_gpu::collision::surface::SurfaceSample_3d;

/// A list of moving shapes in a storage buffer.
public struct SceneSolids {
    /// Number of shapes in use. A count beyond the end of the buffer is treated as the number
    /// that fits.
    count: u32,
    /// The shapes, starting at byte 16. Only the first `count` are used.
    solids: array<Solid_3d>,
}

/// Returns the nearest surface to `point` among `initial` and the shapes in `scene`. Give
/// `point` in the scene, in length units.
///
/// Pass the ground or another surface sampled at the same `point` as `initial`. If there is
/// none, use `gale_gpu::collision::surface::surface_empty_3d`. An empty list returns `initial`
/// unchanged. When surfaces are equally near, `initial` wins, then the earliest shape in the
/// list. Inside several shapes, the deepest overlap wins.
///
/// Set `seconds_ago` to zero for the shapes as uploaded. If an effect takes several steps per
/// frame, pass the time from the end of the step to the end of the frame. The limits of
/// `gale_gpu::collision::solid::solid_at_3d` apply.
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

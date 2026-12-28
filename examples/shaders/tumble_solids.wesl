//! Read the shapes from the physics engine. Every shader in the tumble demo binds the same
//! list, which `demo/tumble.js` uploads once per frame.
//!
//! Link with the WESL feature `own_loop` for browsers that can't pass a pointer to a storage
//! buffer. Both versions give the same results.

import gale_gpu::collision::solid::{solid_nearest_3d, solid_surface_3d};
import gale_gpu::collision::surface::SurfaceSample_3d;
import gale_gpu::host::scene::{SceneSolids, scene_nearest_3d};
import package::tumble_scene::sun;

/// Shapes at the end of the frame.
@group(0) @binding(21) public var<storage, read> solids: SceneSolids;

/// Returns the nearer of `initial` and the closest shape, `seconds_ago` seconds before the
/// end of the frame.
@if(!own_loop)
@must_use
public fn nearest_solid(point: vec3f, seconds_ago: f32, initial: SurfaceSample_3d) -> SurfaceSample_3d {
    return scene_nearest_3d(&solids, point, seconds_ago, initial);
}

/// Returns the nearer of `initial` and the closest shape, `seconds_ago` seconds before the
/// end of the frame.
@if(own_loop)
@must_use
public fn nearest_solid(point: vec3f, seconds_ago: f32, initial: SurfaceSample_3d) -> SurfaceSample_3d {
    var nearest = initial;
    for (var i = 0u; i < min(solids.count, arrayLength(&solids.solids)); i++) {
        nearest = solid_nearest_3d(solids.solids[i], point, seconds_ago, nearest);
    }
    return nearest;
}

/// Returns roughly how much sunlight reaches `point` past the shapes, from 0 to 1. Give the
/// index of a shape in `skipped` to ignore it, so a surface doesn't shade itself.
@must_use
public fn sun_past_solids(point: vec3f, skipped: u32) -> f32 {
    var lit = 1.0;
    for (var i = 0u; i < min(solids.count, arrayLength(&solids.solids)); i++) {
        let solid = solids.solids[i];
        let along = dot(solid.position - point, sun);
        if i == skipped || along <= 0.0 {
            continue;
        }

        // Measure how closely the ray to the sun passes the shape, at the point nearest its
        // centre. Shadows soften with distance.
        let gap = solid_surface_3d(solid, point + along * sun).distance;
        let softness = 0.01 + 0.04 * along;
        lit *= smoothstep(-softness, softness, gap);
    }
    return lit;
}

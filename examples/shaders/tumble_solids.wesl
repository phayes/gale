//! Find surfaces and shadows using the tumble demo's shared list of shapes. `demo/tumble.js`
//! uploads the list once per frame.
//!
//! For browsers that cannot pass storage buffer pointers, link with the WESL feature
//! `own_loop`. Both versions search the same shapes in the same order.

import gale_gpu::collision::solid::{solid_nearest_3d, solid_surface_3d};
import gale_gpu::collision::surface::SurfaceSample_3d;
import gale_gpu::host::scene::{SceneSolids, scene_nearest_3d};
import package::tumble_scene::sun;

/// Positions, orientations and motion at the end of the frame.
@group(0) @binding(21) public var<storage, read> solids: SceneSolids;

/// Returns the sample with the smallest signed distance, starting with `initial`. Evaluate
/// the shapes `seconds_ago` seconds before the frame ends. Ties keep the earlier sample.
@if(!own_loop)
@must_use
public fn nearest_solid(point: vec3f, seconds_ago: f32, initial: SurfaceSample_3d) -> SurfaceSample_3d {
    return scene_nearest_3d(&solids, point, seconds_ago, initial);
}

/// Returns the sample with the smallest signed distance, starting with `initial`. Evaluate
/// the shapes `seconds_ago` seconds before the frame ends. Ties keep the earlier sample.
@if(own_loop)
@must_use
public fn nearest_solid(point: vec3f, seconds_ago: f32, initial: SurfaceSample_3d) -> SurfaceSample_3d {
    var nearest = initial;
    for (var i = 0u; i < min(solids.count, arrayLength(&solids.solids)); i++) {
        nearest = solid_nearest_3d(solids.solids[i], point, seconds_ago, nearest);
    }
    return nearest;
}

/// Estimates the fraction of sunlight reaching `point`, from 0 to 1. Pass a shape's index in
/// `skipped` to keep it from casting a shadow on itself.
@must_use
public fn sun_past_solids(point: vec3f, skipped: u32) -> f32 {
    var lit = 1.0;
    for (var i = 0u; i < min(solids.count, arrayLength(&solids.solids)); i++) {
        let solid = solids.solids[i];
        let along = dot(solid.position - point, sun);
        if i == skipped || along <= 0.0 {
            continue;
        }

        // Sample the ray to the sun where it passes closest to the shape's centre. More
        // distant shapes cast softer shadows.
        let gap = solid_surface_3d(solid, point + along * sun).distance;
        let softness = 0.01 + 0.04 * along;
        lit *= smoothstep(-softness, softness, gap);
    }
    return lit;
}

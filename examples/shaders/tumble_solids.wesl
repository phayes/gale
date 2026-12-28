//! Find surfaces and shadows using the tumble demo's shared list of shapes. `demo/tumble.js`
//! uploads the list once per frame.
//!
//! For browsers that cannot pass storage buffer pointers, link with the WESL feature
//! `own_loop`. That version tests every shape instead of using the grid. Both find the same shapes
//! within 0.1 m.

import gale_gpu::collision::solid::{solid_nearest_3d, solid_surface_3d};
import gale_gpu::collision::surface::SurfaceSample_3d;
import gale_gpu::host::scene::{SceneSolids, scene_nearest_3d};
import gale_gpu::host::scene_grid::{SceneGrid, scene_grid_nearest_3d};
import package::tumble_scene::sun;

/// Positions, orientations and motion at the end of the frame.
@group(0) @binding(21) public var<storage, read> solids: SceneSolids;

/// Shapes near each cell of `solid_grid`, one bit per shape. `note_solids` fills this once per
/// frame.
@if(!own_loop)
@group(0) @binding(22) var<storage, read> near_solids: array<u32>;

/// The grid covers the field up to the top of the smoke. Each cell uses two 32-bit words for up to
/// 64 shapes. Allocate `GRID_WORDS` in `demo/tumble_effects.js`.
///
/// A search distance of one smoke cell also covers grass and leaves, which need only a few
/// centimetres.
public const solid_grid = SceneGrid(vec3f(-5.5, -0.5, -5.5), 0.5, vec3u(22u, 11u, 22u), 2u, 0.1, 0.05);

/// Returns the surface with the smallest signed distance, including `initial`. The grid covers all
/// shapes within 0.1 m and may omit more distant shapes. Sample `seconds_ago` seconds before the
/// end of the frame. The earlier sample wins a tie.
@if(!own_loop)
@must_use
public fn touching_solid(point: vec3f, seconds_ago: f32, initial: SurfaceSample_3d) -> SurfaceSample_3d {
    return scene_grid_nearest_3d(&solids, solid_grid, &near_solids, point, seconds_ago, initial);
}

/// Returns the sample with the smallest signed distance, starting with `initial`. Evaluate
/// the shapes `seconds_ago` seconds before the frame ends. Ties keep the earlier sample.
@if(own_loop)
@must_use
public fn touching_solid(point: vec3f, seconds_ago: f32, initial: SurfaceSample_3d) -> SurfaceSample_3d {
    return nearest_solid(point, seconds_ago, initial);
}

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

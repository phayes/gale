//! Find surfaces and shadows using the tumble demo's shared list of shapes. `demo/tumble.js`
//! uploads the list once per frame.
//!
//! For browsers that cannot pass storage buffer pointers, link with the WESL feature
//! `own_loop`. Both versions search the same shapes in the same order.

import gale_gpu::collision::solid::{solid_nearest_3d, solid_surface_3d};
import gale_gpu::collision::surface::SurfaceSample_3d;
import gale_gpu::host::scene::{SceneSolids, scene_nearest_3d};
import gale_gpu::host::scene_grid::{SceneGrid, scene_grid_first_word, scene_grid_nearest_3d, scene_grid_outside};
import package::tumble_scene::sun;

/// Positions, orientations and motion at the end of the frame.
@group(0) @binding(21) public var<storage, read> solids: SceneSolids;

/// Shapes near each cell of `solid_grid`, one bit per shape. `note_solids` fills this once per
/// frame.
@if(!own_loop)
@group(0) @binding(22) public var<storage, read> near_solids: array<u32>;

/// Grid that covers the whole field up to the top of the smoke. It holds up to 64 shapes.
/// `demo/tumble_effects.js` allocates `GRID_WORDS` words, the number of cells times two.
///
/// The reach of one smoke cell also suits grass and leaves, which only look a few centimetres
/// away.
public const solid_grid = SceneGrid(vec3f(-5.5, -0.5, -5.5), 0.5, vec3u(22u, 11u, 22u), 2u, 0.1, 0.05);

/// Returns false if every shape stays further than 0.1 m from `point` during this frame. True
/// means that a shape may be nearer.
@if(!own_loop)
@must_use
public fn has_solid_near(point: vec3f) -> bool {
    let word = scene_grid_first_word(solid_grid, point);
    return word == scene_grid_outside || solids.count > 64u || (near_solids[word] | near_solids[word + 1u]) != 0u;
}

/// Returns true, because this version doesn't note which shapes are near.
@if(own_loop)
@must_use
public fn has_solid_near(point: vec3f) -> bool {
    return true;
}

/// Returns the sample with the smallest signed distance, starting with `initial`. Only finds
/// shapes within 0.1 m. Evaluate the shapes `seconds_ago` seconds before the frame ends. Ties
/// keep the earlier sample.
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

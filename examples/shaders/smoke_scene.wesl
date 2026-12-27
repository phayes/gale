//! Share the grid, ball and camera settings between the smoke shaders.
//! World positions are in metres, with the ground at `y = 0` and positive y pointing up.

import gale_physics::collision::surface::{SurfaceSample_3d, surface_from_grad_3d, surface_nearest_3d};
import gale_physics::solvers::gas::GasMaterial;
import nibe_gpu::geom::box::{Box_3d_f32, box_ray_interval_3d};
import nibe_gpu::sdf::gradient::sdf_sphere_grad;

/// Settings for one simulation step. `writeStep` in `demo/smoke_box.js` writes
/// 128 bytes, with `material` starting at byte 96.
public struct SmokeStep {
    /// Position of the ball's centre when the step ends.
    ball: vec3f,
    /// Ball radius in metres. Set it to zero to let air pass freely.
    ball_radius: f32,
    /// Motion of the ball along each axis in metres per second.
    ball_velocity: vec3f,
    /// Time to advance in seconds. Use the same positive value for every step.
    dt: f32,
    /// World position of the grid corner with the smallest x, y and z.
    origin: vec3f,
    /// Edge length of each cubic cell in metres. Must be positive.
    spacing: f32,
    /// Wind entering the grid, in metres per second along each axis.
    wind: vec3f,
    /// Elapsed simulation time in seconds. This controls how the heat varies.
    time: f32,
    /// World position where the plume starts.
    source: vec3f,
    /// Radius of the spherical source in metres. Zero stops the supply.
    source_radius: f32,
    /// Density the source supplies at full strength. The demo uses 1.
    source_smoke: f32,
    /// Temperature rise above the surrounding air in kelvin, before flicker.
    source_heating: f32,
    /// How strongly the air rises and swirls and how fast the smoke thins and cools.
    @align(16) material: GasMaterial,
}

/// Camera and lighting settings for one frame. `demo/smoke.js` and `demo/benchmark.js`
/// write six groups of four floats each (96 bytes).
public struct SmokeView {
    /// World position of the camera.
    eye: vec3f,
    /// Width of one full-resolution pixel in metres, one metre ahead of the camera.
    pixel: f32,
    /// Vector from the image centre to the right edge at that same distance.
    right: vec3f,
    /// Scale of the fine curls in cell widths. Zero shows the simulated smoke alone.
    detail: f32,
    /// Vector from the image centre to the top edge one metre ahead of the camera.
    up: vec3f,
    /// Upward offset of the repeating curl pattern in metres.
    detail_rise: f32,
    /// Unit vector pointing from the camera into the scene.
    forward: vec3f,
    /// Cell width in metres. Use the same value as in `SmokeStep`.
    spacing: f32,
    /// World position of the grid corner given by `SmokeStep.origin`.
    origin: vec3f,
    /// Ball radius in metres. Use zero to hide the ball and its shadow.
    ball_radius: f32,
    /// World position of the ball's centre for this frame.
    ball: vec3f,
    /// Optical depth per metre at smoke density 1. Use a nonnegative value.
    /// At 1, about 37% of direct light passes through a metre of that smoke.
    thickness: f32,
}

/// Unit vector pointing from the scene towards the sun.
public const sun = vec3f(0.6, 0.64, -0.48);

/// Returns true if `cell` lies in a layer reserved for outside air.
/// `dims` gives the number of cells along each axis. The first layer and
/// the last two are outside, so each axis needs at least four cells to
/// leave room for smoke.
@must_use
public fn is_outer(cell: vec3u, dims: vec3u) -> bool {
    return any(cell == vec3u(0)) || any(cell + 2 >= dims);
}

/// Returns three flags for the faces of `cell` that point towards decreasing
/// x, y and z, in that order. A flag is true if at least one cell sharing
/// that face is inside the box (`is_outer` returns false for that cell).
///
/// An outside cell can still store the velocity on a boundary face.
/// Reset only the faces marked false to the wind velocity each step.
@must_use
public fn touches_inside(cell: vec3u, dims: vec3u) -> vec3<bool> {
    let within = (cell >= vec3u(1)) & (cell + 2 < dims);
    let along = (cell >= vec3u(1)) & (cell + 1 < dims);
    return along & vec3(within.y && within.z, within.x && within.z, within.x && within.y);
}

/// Returns the signed distance in metres, outward normal and velocity in metres
/// per second of the ground or ball at `point`. The smaller signed distance wins.
/// A negative distance places the point inside a solid.
@must_use
public fn solid_surface(step: SmokeStep, point: vec3f) -> SurfaceSample_3d {
    let ground = SurfaceSample_3d(point.y, vec3f(0.0, 1.0, 0.0), vec3f(0.0));
    if step.ball_radius <= 0.0 {
        return ground;
    }
    let ball = surface_from_grad_3d(sdf_sphere_grad(point - step.ball, step.ball_radius), step.ball_velocity);
    return surface_nearest_3d(ground, ball);
}

/// Maps a world position to coordinates in the 3D `gas` texture. Each axis runs
/// from 0 to 1 across the grid. Positions outside the grid stay outside that range
/// on at least one axis.
@must_use
public fn grid_uv(view: SmokeView, gas: texture_3d<f32>, point: vec3f) -> vec3f {
    return (point - view.origin) / (view.spacing * vec3f(textureDimensions(gas)));
}

/// Returns the entry and exit values of `t` for `start + t * direction` inside the
/// above-ground part of the grid. Only the interval from 0 to `far` counts. With a
/// unit direction, `t` measures metres. Entry exceeds exit if the ray misses.
@must_use
public fn grid_span(view: SmokeView, gas: texture_3d<f32>, start: vec3f, direction: vec3f, far: f32) -> vec2f {
    let size = view.spacing * vec3f(textureDimensions(gas));

    // Start at ground level even though the grid extends below it.
    let low = vec3f(view.origin.x, 0.0, view.origin.z);
    return box_ray_interval_3d(Box_3d_f32(low, view.origin + size), start, direction, 0.0, far);
}

/// Returns the density at `uv`, fading the smoke near the sides and top to hide
/// the box edges. Store density in the red channel of the 3D `gas` texture at level 0.
/// Use linear filtering and clamp to edge on all axes.
@must_use
public fn smoke_density(gas: texture_3d<f32>, smooth_sampler: sampler, uv: vec3f) -> f32 {
    let sides = smoothstep(vec2f(0.0), vec2f(0.08), 0.5 - abs(uv.xz - 0.5));
    let top = 1.0 - smoothstep(0.8, 0.98, uv.y);
    return textureSampleLevel(gas, smooth_sampler, uv, 0.0).x * sides.x * sides.y * top;
}

/// Returns how much direct sunlight reaches `point` past the ball, from 0 in full
/// shadow to 1 in full sun. The shadow softens as the ball gets farther away.
@must_use
public fn ball_shadow(view: SmokeView, point: vec3f) -> f32 {
    let to_ball = view.ball - point;
    let along = dot(to_ball, sun);
    if view.ball_radius <= 0.0 || along <= 0.0 {
        return 1.0;
    }
    let gap = distance(to_ball, along * sun) - view.ball_radius;
    let softness = 0.01 + 0.03 * along;
    return smoothstep(-softness, softness, gap);
}

//! Locate the ground, walker and moving mist grid for simulation and drawing. World
//! coordinates use metres with positive y upwards.

import gale_physics::collision::surface::{
    SurfaceSample_3d,
    surface_from_grad_3d,
    surface_from_height_3d,
    surface_nearest_3d,
};
import gale_physics::effects::mist::{MistLayer, mist_density, mist_refill};
import gale_physics::solvers::gas::{GasMaterial, gas_departure, gas_lift, gas_move_velocity, gas_open};
import nibe_gpu::memory::moving_grid::moving_grid_contains_3d;
import nibe_gpu::sdf::gradient::sdf_capsule_grad_3d;
import package::gas_grid::{is_outer, touches_inside};

/// Describes one update of the moving grid. The 160-byte buffer from `writeStep` in
/// `demo/mist_window.js` places `material` at byte 96 and `layer` at byte 128.
public struct MistStep {
    /// Grid origin in whole cells relative to the world origin.
    corner: vec3i,
    /// Duration in seconds. Keep it positive and constant across steps.
    dt: f32,
    /// Change in `corner` since the previous step, in cells. To start fresh, shift
    /// farther than the grid spans along at least one axis.
    shift: vec3i,
    /// Width of a cubic cell in metres. Use a positive value.
    spacing: f32,
    /// Outside air velocity in m/s. The demo uses a horizontal wind.
    wind: vec3f,
    /// Walker radius in metres. A nonpositive value disables the walker.
    walker_radius: f32,
    /// World position of the walker's feet at the end of this step, in metres.
    feet: vec3f,
    /// Total height in metres, including the rounded ends. Use at least twice the
    /// radius.
    walker_height: f32,
    /// Walker velocity in m/s, including any climb or descent.
    walker_velocity: vec3f,
    /// Total wind displacement along x and z in metres.
    drift: vec2f,
    /// Controls how strongly excess mist sinks and how much the air swirls.
    @align(16) material: GasMaterial,
    /// Density pattern and recovery rate for the layer.
    @align(16) layer: MistLayer,
}

/// Describes the view of the mist for one frame. In the 144-byte buffer from
/// `demo/mist.js`, `layer` starts at byte 112.
public struct MistView {
    /// Camera position in world metres.
    eye: vec3f,
    /// Full-resolution pixel width in metres on a plane one metre in front of the
    /// camera.
    pixel: f32,
    /// Offset from the centre of that plane to the image's right edge.
    right: vec3f,
    /// Strength of the extra curls added when drawing. Zero disables them.
    detail: f32,
    /// Offset from the image centre to the top edge on the same plane.
    up: vec3f,
    /// Optical depth per metre at density 1. Use a nonnegative value. Larger values hide
    /// more of the background.
    thickness: f32,
    /// Unit vector along the camera's line of sight.
    forward: vec3f,
    /// Width of a grid cell in metres. Match `MistStep.spacing`.
    spacing: f32,
    /// Grid origin in whole cells from the most recent `MistStep`.
    corner: vec3i,
    /// Use 1 to mark the simulation boundary on the ground or 0 to hide it.
    outline: f32,
    /// World position of the walker's feet in metres.
    feet: vec3f,
    walker_radius: f32,
    /// Accumulated wind displacement along x and z in metres.
    drift: vec2f,
    walker_height: f32,
    /// Layer settings for the undisturbed mist beyond the grid.
    @align(16) layer: MistLayer,
}

/// Air velocity and mist density after the flow carries them to a new cell.
public struct MovedCell {
    /// Signed speeds in m/s across the low x, y and z faces respectively.
    air: vec3f,
    /// Density sampled at the centre of the cell.
    density: f32,
}

/// Returns ground height in metres followed by the slopes along x and z. Pass the
/// horizontal position in metres. The walker follows the same terrain in `groundHeight`
/// in `demo/mist.js`.
@must_use
public fn ground_at(place: vec2f) -> vec3f {
    let a = 0.23 * place.x + 0.5;
    let b = 0.19 * place.y;
    let c = 0.41 * place.x - 0.37 * place.y;
    return vec3f(
        0.22 * sin(a) * cos(b) + 0.1 * sin(c),
        0.22 * 0.23 * cos(a) * cos(b) + 0.1 * 0.41 * cos(c),
        -0.22 * 0.19 * sin(a) * sin(b) - 0.1 * 0.37 * cos(c),
    );
}

/// Returns the distance in metres to the walker in x and its gradient in yzw. The
/// distance is negative inside. Model the walker as an upright capsule starting at
/// `feet`, with total `height` at least twice its `radius`.
@must_use
public fn walker_grad(point: vec3f, feet: vec3f, height: f32, radius: f32) -> vec4f {
    let low = feet + vec3f(0.0, radius, 0.0);
    let high = feet + vec3f(0.0, height - radius, 0.0);
    return sdf_capsule_grad_3d(point, low, high, radius);
}

/// Returns the signed distance in metres, outward normal and velocity in m/s for the
/// nearer of the ground and walker. With the walker disabled, only the ground
/// contributes.
@must_use
public fn solid_surface(step: MistStep, point: vec3f) -> SurfaceSample_3d {
    let land = ground_at(point.xz);
    let ground = surface_from_height_3d(point.y - land.x, land.yz, vec3f(0.0));
    if step.walker_radius <= 0.0 {
        return ground;
    }
    let walker = walker_grad(point, step.feet, step.walker_height, step.walker_radius);
    return surface_nearest_3d(ground, surface_from_grad_3d(walker, step.walker_velocity));
}

/// Returns a world position in metres. Measure `cell` in cell widths from the grid
/// origin. Add 0.5 on each axis to sample the cell centre.
@must_use
public fn world_position(step: MistStep, cell: vec3f) -> vec3f {
    return step.spacing * (vec3f(step.corner) + cell);
}

/// Returns the undisturbed density at the cell centre, accounting for local ground
/// height and wind drift.
@must_use
public fn normal_density(step: MistStep, cell: vec3u) -> f32 {
    let centre = world_position(step, vec3f(cell) + 0.5);
    return mist_density(centre.xz, centre.y - ground_at(centre.xz).x, step.drift, step.layer);
}

/// Returns the air velocity and mist density carried to `cell` in the new grid. Newly
/// exposed cells start with the wind and undisturbed mist. Outside cells also use
/// undisturbed mist, but faces shared with inner cells can retain their velocity.
///
/// Supply matching textures from the previous grid. Store the three face speeds in RGB
/// of `velocity` and the density in red of `mist`. Use linear filtering and clamp to the
/// edges.
@must_use
public fn move_cell(
    step: MistStep,
    velocity: texture_3d<f32>,
    mist: texture_3d<f32>,
    smooth_sampler: sampler,
    cell: vec3u,
) -> MovedCell {
    let dims = textureDimensions(velocity);
    let fresh = MovedCell(step.wind, normal_density(step, cell));
    let old_cell = vec3i(cell) + step.shift;
    if !moving_grid_contains_3d(old_cell, vec3i(0), dims) {
        return fresh;
    }

    let from_cell = vec3u(old_cell);
    let air = gas_move_velocity(velocity, smooth_sampler, from_cell, step.spacing, step.dt);
    let from_uv = gas_departure(velocity, smooth_sampler, from_cell, step.spacing, step.dt);
    let density = textureSampleLevel(mist, smooth_sampler, from_uv, 0.0).x;

    // Keep a face velocity only if it bordered the interior in both grids. Otherwise a
    // grid following the wind can accelerate the same air repeatedly at its edge.
    let is_kept = touches_inside(cell, dims) & touches_inside(from_cell, dims);
    return MovedCell(
        select(fresh.air, air, is_kept),
        select(density, fresh.density, is_outer(cell, dims)),
    );
}

/// Returns the recovered density in x and its signed difference from normal in y. Supply
/// the density from `move_cell` in the red channel of `mist`.
///
/// Outside cells stay at normal density. The walker displaces mist, while the ground
/// retains normal density so the layer looks continuous down to the surface.
@must_use
public fn settle_cell(step: MistStep, mist: texture_3d<f32>, cell: vec3u) -> vec2f {
    let normal = normal_density(step, cell);
    if is_outer(cell, textureDimensions(mist)) {
        return vec2f(normal, 0.0);
    }
    let recovered = mist_refill(textureLoad(mist, cell, 0).x, normal, step.layer, step.dt);

    // Clear the fraction occupied by the walker before restoring mist below ground.
    let centre = world_position(step, vec3f(cell) + 0.5);
    var density = recovered;
    if step.walker_radius > 0.0 {
        let walker = walker_grad(centre, step.feet, step.walker_height, step.walker_radius);
        density *= gas_open(walker.x, step.spacing);
    }
    density = mix(normal, density, gas_open(centre.y - ground_at(centre.xz).x, step.spacing));
    return vec2f(density, density - normal);
}

/// Direction towards the sun, approximately one unit long.
public const sun = vec3f(-0.3502, 0.2201, -0.9105);

/// Returns texture coordinates for a world point in metres. Each axis runs from 0 to 1
/// across the grid and continues beyond that range outside it.
@must_use
public fn grid_uv(view: MistView, mist: texture_3d<f32>, point: vec3f) -> vec3f {
    return (point / view.spacing - vec3f(view.corner)) / vec3f(textureDimensions(mist));
}

/// Returns the weight of simulated mist at `uv`. It fades from 1 to 0 over eight cells
/// at the sides and two at the top of the interior. Use undisturbed mist for the
/// remaining weight. There is no fade at the bottom.
@must_use
public fn grid_share(mist: texture_3d<f32>, uv: vec3f) -> f32 {
    let dims = vec3f(textureDimensions(mist));
    let cell = uv * dims;
    let sides = min(cell.xz - 1.0, dims.xz - 2.0 - cell.xz);
    return smoothstep(0.0, 8.0, min(sides.x, sides.y)) * smoothstep(0.0, 2.0, dims.y - 2.0 - cell.y);
}

/// Returns the density at a world point in metres. The simulation blends into
/// undisturbed mist at the sides and top. Sample the red channel of `mist` with linear
/// filtering and clamp to the edges.
@must_use
public fn density_at(view: MistView, mist: texture_3d<f32>, smooth_sampler: sampler, point: vec3f) -> f32 {
    let normal = mist_density(point.xz, point.y - ground_at(point.xz).x, view.drift, view.layer);
    let uv = grid_uv(view, mist, point);
    let share = grid_share(mist, uv);
    if share <= 0.0 {
        return normal;
    }
    return mix(normal, textureSampleLevel(mist, smooth_sampler, uv, 0.0).x, share);
}

/// Returns upward acceleration in m/s² through the bottom face. Pass `settle_cell`
/// results for this cell as `own` and its lower neighbour as `below`.
@must_use
public fn settling_lift(step: MistStep, own: vec2f, below: vec2f) -> f32 {
    return gas_lift(0.5 * (own.y + below.y), 0.0, step.material);
}

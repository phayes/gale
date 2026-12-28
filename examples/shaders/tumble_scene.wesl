//! Share the field, lighting and smoke grid across the tumble demo's shaders. Measure
//! positions in metres. The ground is at `y = 0` and positive y points up.

import gale_gpu::fields::wind::Wind;
import nibe_gpu::geom::box::{Box_3d_f32, box_ray_interval_3d};
import nibe_gpu::noise::gradient::gradient_noise_2d;
import package::smoke_scene::smoke_density;

/// Settings for one grass and leaf update. `stepSettings` in `demo/tumble_effects.js` writes
/// all 96 bytes.
public struct TumbleStep {
    /// Duration of this update in seconds.
    dt: f32,
    /// Number of previous updates. The first update uses 0.
    frame: u32,
    /// Wind over the field, including gusts.
    @align(16) wind: Wind,
}

/// Camera settings for one frame. `demo/tumble.js` writes the result of `aim` as four groups
/// of four floats.
public struct TumbleView {
    /// Camera position in metres.
    eye: vec3f,
    /// Unit vector from the camera towards the centre of the picture.
    forward: vec3f,
    /// Vector from the image centre to the right edge on a plane one metre ahead of the
    /// camera.
    right: vec3f,
    /// Vector from the centre to the top edge of the same plane.
    up: vec3f,
}

/// Radius in metres of the round field centred at the origin.
public const field_radius = 5.2;
/// Centre of the clearing in x and z, in metres. Smoke rises here.
public const clearing = vec2f(0.9, 0.3);

/// Width of a smoke cell in metres. Match `SPACING` in `demo/tumble_effects.js`.
public const smoke_spacing = 0.1;
// Cells along each axis. Match `CELLS` in `demo/tumble_effects.js`.
const smoke_cells = vec3f(48.0);
/// Corner with the lowest x, y and z coordinates, in metres. The centres of the first inner
/// layer of cells lie at ground level.
public const smoke_corner = vec3f(clearing.x - 2.4, -0.15, clearing.y - 2.4);
/// Optical depth per metre at smoke density 1. Increase it to let less light through.
public const smoke_thickness = 14.0;

/// Unit vector towards the sun.
public const sun = vec3f(-0.4949, 0.7071, 0.5051);
/// Direct sunlight in linear RGB.
public const sunlight = vec3f(2.7, 2.35, 1.85);
/// Light from the whole sky in linear RGB.
public const skylight = vec3f(0.42, 0.52, 0.68);

/// Distance in metres along the camera axis to the near plane. Closer points are hidden.
public const near = 0.05;

/// Projects a world position to clip space. After division by w, depth is `near` divided by
/// distance along the camera axis. It starts at 1 on the near plane and approaches 0 in the
/// distance.
@must_use
public fn project(view: TumbleView, point: vec3f) -> vec4f {
    let offset = point - view.eye;
    let across = dot(offset, view.right) / dot(view.right, view.right);
    let above = dot(offset, view.up) / dot(view.up, view.up);
    return vec4f(across, above, near, dot(offset, view.forward));
}

/// Returns grass cover from 0 for bare ground to 1 for full cover. The clearing and the
/// ground outside the field are bare.
@must_use
public fn grass_cover(place: vec2f) -> f32 {
    let edge = 1.7 + 0.5 * gradient_noise_2d(1.3 * place, 3u);
    let outside = smoothstep(edge, edge + 0.6, distance(place, clearing));
    return outside * (1.0 - smoothstep(field_radius - 0.8, field_radius, length(place)));
}

/// Maps a world position to smoke texture coordinates. Each axis runs from 0 to 1 across the
/// grid.
@must_use
public fn smoke_uv(point: vec3f) -> vec3f {
    return (point - smoke_corner) / (smoke_spacing * smoke_cells);
}

/// Returns the values of `t` where the ray `start + t * direction` enters and leaves the
/// above-ground smoke grid. The search covers 0 to 100. Entry exceeds exit on a miss.
@must_use
public fn smoke_span(start: vec3f, direction: vec3f) -> vec2f {
    let low = vec3f(smoke_corner.x, 0.0, smoke_corner.z);
    let high = smoke_corner + smoke_spacing * smoke_cells;
    return box_ray_interval_3d(Box_3d_f32(low, high), start, direction, 0.0, 100.0);
}

/// Estimates the fraction of sunlight reaching `point` through smoke, from 0 to 1. Supply
/// smoke density in the red channel of `gas` and use a positive number of steps.
@must_use
public fn sun_through_smoke(gas: texture_3d<f32>, smooth_sampler: sampler, point: vec3f, steps: u32) -> f32 {
    let span = smoke_span(point, sun);
    if span.x >= span.y {
        return 1.0;
    }
    let stride = (span.y - span.x) / f32(steps);
    var sum = 0.0;
    for (var i = 0u; i < steps; i++) {
        let place = point + (span.x + (f32(i) + 0.5) * stride) * sun;
        sum += smoke_density(gas, smooth_sampler, smoke_uv(place));
    }
    return exp(-smoke_thickness * sum * stride);
}

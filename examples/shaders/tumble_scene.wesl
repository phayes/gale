//! Share the field, its clearing, the light and the smoke grid between the shaders of the
//! tumble demo. World positions are in metres, with the ground at `y = 0` and positive y
//! pointing up.

import gale_gpu::fields::wind::Wind;
import nibe_gpu::geom::box::{Box_3d_f32, box_ray_interval_3d};
import nibe_gpu::noise::gradient::gradient_noise_2d;
import package::smoke_scene::smoke_density;

/// Settings for moving the grass and leaves by one frame. `writeStep` in `demo/tumble.js`
/// writes 96 bytes.
public struct TumbleStep {
    /// Time to simulate in seconds.
    dt: f32,
    /// Number of updates since the page opened, starting at 0.
    frame: u32,
    /// Breeze over the field.
    @align(16) wind: Wind,
}

/// Camera settings for one frame, four groups of four floats. `writeView` in
/// `demo/tumble.js` fills them from `aim`.
public struct TumbleView {
    /// World position of the camera.
    eye: vec3f,
    /// Unit vector from the camera towards the centre of the picture.
    forward: vec3f,
    /// On a plane one metre ahead, the vector from the centre to the right edge.
    right: vec3f,
    /// Vector from the centre to the top edge of the same plane.
    up: vec3f,
}

/// Radius in metres of the round field centred at the origin.
public const field_radius = 5.2;
/// Centre of the bare clearing, where the smoke rises. Match `CLEARING` in `demo/tumble.js`.
public const clearing = vec2f(0.9, 0.3);

/// Width of a smoke cell in metres. Match `SPACING` in `demo/tumble.js`.
public const smoke_spacing = 0.1;
// Cells along x and z. Match `CELLS` in `demo/tumble.js`.
const smoke_cells = vec3f(48.0);
/// Corner of the smoke grid with the smallest x, y and z. The first inner row of cells
/// starts at ground level.
public const smoke_corner = vec3f(clearing.x - 2.4, -0.15, clearing.y - 2.4);
/// Optical depth per metre of smoke at density 1. Larger values make it harder to see through.
public const smoke_thickness = 14.0;

/// Unit vector towards the sun.
public const sun = vec3f(-0.4949, 0.7071, 0.5051);
/// Direct sunlight in linear RGB.
public const sunlight = vec3f(2.7, 2.35, 1.85);
/// Light from the whole sky in linear RGB.
public const skylight = vec3f(0.42, 0.52, 0.68);

/// Distance in metres from the camera to the nearest visible surface.
public const near = 0.05;

/// Projects a world position to clip space. Depth is `near` divided by the distance along the
/// camera axis, so 1 is nearest and 0 is infinitely far.
@must_use
public fn project(view: TumbleView, point: vec3f) -> vec4f {
    let offset = point - view.eye;
    let across = dot(offset, view.right) / dot(view.right, view.right);
    let above = dot(offset, view.up) / dot(view.up, view.up);
    return vec4f(across, above, near, dot(offset, view.forward));
}

/// Returns how much grass grows at a place on the ground, from 0 in the clearing and outside
/// the field to 1 in deep grass.
@must_use
public fn grass_cover(place: vec2f) -> f32 {
    let edge = 1.7 + 0.5 * gradient_noise_2d(1.3 * place, 3u);
    let outside = smoothstep(edge, edge + 0.6, distance(place, clearing));
    return outside * (1.0 - smoothstep(field_radius - 0.8, field_radius, length(place)));
}

/// Maps a world position to coordinates in the smoke grid's textures, from 0 to 1 inside it.
@must_use
public fn smoke_uv(point: vec3f) -> vec3f {
    return (point - smoke_corner) / (smoke_spacing * smoke_cells);
}

/// Returns the entry and exit values of `t` for `start + t * direction` inside the smoke grid.
/// Only the interval from 0 to 100 counts. Entry exceeds exit if the ray misses.
@must_use
public fn smoke_span(start: vec3f, direction: vec3f) -> vec2f {
    let low = vec3f(smoke_corner.x, 0.0, smoke_corner.z);
    let high = smoke_corner + smoke_spacing * smoke_cells;
    return box_ray_interval_3d(Box_3d_f32(low, high), start, direction, 0.0, 100.0);
}

/// Returns the fraction of sunlight that reaches `point` through the smoke, from 0 to 1.
/// Pass the smoke density in the red channel of `gas`.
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

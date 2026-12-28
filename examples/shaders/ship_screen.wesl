//! Find where the ship or sea blocks the view so smoke and mist behind them stay hidden.

import package::ocean_scene::view_angle;
import package::ship_look::{scene, view};

/// Bind the scene's depth texture before drawing smoke or mist. It stores several
/// depths per pixel so a thin rope can cover just part of a pixel.
@group(0) @binding(15) var scene_depth: texture_depth_multisampled_2d;

// Use the same near clipping distance in metres as `ocean_camera.wesl`.
const near_plane = 0.3;

/// Returns a corner of a triangle that covers the screen. Use indices 0, 1 and 2.
@must_use
public fn screen_corner(index: u32) -> vec4f {
    return vec4f(f32(index & 1u) * 4.0 - 1.0, f32(index >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

/// Returns the direction from the camera through `pixel`, measured in full-size pixels
/// from the top left. Each unit along this ray moves one metre forward along the
/// camera axis, even at the edges of the screen.
@must_use
public fn view_ray(pixel: vec2f) -> vec3f {
    let place = pixel / vec2f(textureDimensions(scene_depth)) * 2.0 - 1.0;
    let top = tan(0.5 * view_angle);
    return top * (scene.aspect * place.x * view.axes[0] - place.y * view.axes[1]) - view.axes[2];
}

/// Returns how many depth readings each pixel holds.
@must_use
public fn depth_samples() -> u32 {
    return textureNumSamples(scene_depth);
}

/// Returns the depth at sample `index` of a full-size pixel, in metres along the
/// camera axis. Use indices from 0 through `depth_samples() - 1`. Coordinates past
/// the right or bottom edge use the last column or row. Sky counts as 300 km away.
@must_use
public fn sample_distance(pixel: vec2u, index: u32) -> f32 {
    let place = min(pixel, textureDimensions(scene_depth) - 1u);
    return near_plane / max(textureLoad(scene_depth, place, index), 1e-6);
}

/// Returns the stopping depth for `cell` in the half-size image, in metres along the
/// camera axis. Each cell covers a 2 × 2 block of full-size pixels.
///
/// Adjacent cells take turns using the nearest and farthest depths in their blocks.
/// At the edge of a rope, this gives the full-size image a view of both the rope
/// and the background beside it.
@must_use
public fn block_distance(cell: vec2u) -> f32 {
    var range = vec2f(1e6, 0.0);
    for (var i = 0u; i < 4u; i++) {
        for (var j = 0u; j < depth_samples(); j++) {
            let hit = sample_distance(2u * cell + vec2u(i & 1u, i >> 1u), j);
            range = vec2f(min(range.x, hit), max(range.y, hit));
        }
    }
    return select(range.y, range.x, ((cell.x + cell.y) & 1u) == 0u);
}

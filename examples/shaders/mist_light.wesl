//! Estimate how much direct sunlight reaches each part of the mist. Run `light_mist`
//! after the last simulation step of each frame. Cover the same region as the mist grid
//! with one invocation per lighting texel.

import nibe_gpu::light::medium::beer_lambert;
import package::mist_scene::{MistView, density_at, sun};

@group(0) @binding(0) var<uniform> view: MistView;
@group(0) @binding(1) var smooth_sampler: sampler;
@group(0) @binding(2) var mist: texture_3d<f32>;
// Red gives the fraction of sunlight transmitted by mist. The drawing pass adds the
// walker's shadow.
@group(0) @binding(3) var light_out: texture_storage_3d<rgba16float, write>;

const sun_steps = 16u;

// Sample the mist at regular intervals along the path to the sun.
@compute @workgroup_size(4, 4, 4)
fn light_mist(@builtin(global_invocation_id) texel: vec3u) {
    let size = view.spacing * vec3f(textureDimensions(mist));
    let corner = view.spacing * vec3f(view.corner);
    let point = corner + size * (vec3f(texel) + 0.5) / vec3f(textureDimensions(light_out));

    // Stop 2.4 layer depths above the walker's feet, where a level layer would be nearly
    // clear.
    let above = max(view.feet.y + 2.4 * view.layer.depth - point.y, 0.0);
    let stride = above / (sun.y * f32(sun_steps));
    var sum = 0.0;
    for (var i = 0u; i < sun_steps; i++) {
        sum += density_at(view, mist, smooth_sampler, point + (f32(i) + 0.5) * stride * sun);
    }
    let direct = beer_lambert(view.thickness * sum * stride).transmittance;
    textureStore(light_out, texel, vec4f(direct, 0.0, 0.0, 0.0));
}

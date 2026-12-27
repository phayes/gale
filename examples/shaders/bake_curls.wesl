//! Add fine swirls to smoke and mist without simulating them on the grid. Run
//! `bake_curls` once at startup and reuse the texture when drawing each frame.

import nibe_gpu::noise::curl::curl_noise_periodic_3d;

@group(0) @binding(0) var curls_out: texture_storage_3d<rgba16float, write>;

// Combine two sizes of curl in a pattern that repeats seamlessly along all three axes.
@compute @workgroup_size(4, 4, 4)
fn bake_curls(@builtin(global_invocation_id) texel: vec3u) {
    let place = (vec3f(texel) + 0.5) / vec3f(textureDimensions(curls_out));
    let large = curl_noise_periodic_3d(6.0 * place, vec3i(6), 1u);
    let small = curl_noise_periodic_3d(13.0 * place, vec3i(13), 2u);
    textureStore(curls_out, texel, vec4f(large + 0.5 * small, 0.0));
}

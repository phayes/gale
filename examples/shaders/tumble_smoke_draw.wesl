//! Draw the smoke over the finished tumble scene. Draw three vertices with `screen_vertex`
//! at the size of the canvas. Blend with `one` for the source colour and `src-alpha` for the
//! destination.

import nibe_gpu::colour::tone_map::tone_map_aces_narkowicz_vec3f;
import nibe_gpu::filtering::dither::bayer_threshold;
import nibe_gpu::light::medium::beer_lambert;
import package::smoke_scene::smoke_density;
import package::tumble_scene::{
    TumbleView, near, skylight, smoke_span, smoke_spacing, smoke_thickness, smoke_uv, sun_through_smoke, sunlight
};

@group(0) @binding(0) var<uniform> view: TumbleView;
@group(0) @binding(5) var gas: texture_3d<f32>;
@group(0) @binding(6) var smooth_sampler: sampler;
// Depth of the finished scene, with four samples per pixel.
@group(0) @binding(7) var scene_depth: texture_depth_multisampled_2d;

// Draw one triangle large enough to fill the screen.
@vertex
fn screen_vertex(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    return vec4f(f32(index & 1u) * 4.0 - 1.0, f32(index >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

// Return the light from the smoke. Alpha is the fraction of light that passes from behind.
@fragment
fn blend_smoke(@builtin(position) position: vec4f) -> @location(0) vec4f {
    // One unit along the ray moves one metre along the camera axis.
    let place = 2.0 * position.xy / vec2f(textureDimensions(scene_depth)) - 1.0;
    let ray = view.forward + place.x * view.right - place.y * view.up;
    let span = smoke_span(view.eye, ray);
    if span.x >= span.y {
        return vec4f(0.0, 0.0, 0.0, 1.0);
    }

    // Find where each of the pixel's four samples meets the scene.
    var hits: vec4f;
    for (var i = 0u; i < 4u; i++) {
        hits[i] = near / max(textureLoad(scene_depth, vec2u(position.xy), i), 1e-6);
    }

    // Step through the smoke. Each sample stops at its own surface, so thin blades of
    // grass keep smooth edges.
    let ray_length = length(ray);
    let steps = clamp(ceil((span.y - span.x) * ray_length / smoke_spacing), 1.0, 80.0);
    let stride = (span.y - span.x) / steps;
    let start = bayer_threshold(vec2u(position.xy), 4u);
    var light = vec3f(0.0);
    var clear = vec4f(1.0);
    for (var i = 0.0; i < steps; i += 1.0) {
        let depth = span.x + (i + start) * stride;
        let in_front = vec4f(vec4f(depth) < hits);
        if all(clear * in_front < vec4f(0.005)) {
            break;
        }
        let point = view.eye + depth * ray;
        let density = smoke_density(gas, smooth_sampler, smoke_uv(point));
        if density < 0.002 {
            continue;
        }

        // Let some light through even deep smoke to approximate light scattered inside it.
        let weights = beer_lambert(smoke_thickness * density * stride * ray_length);
        let reaching = mix(sun_through_smoke(gas, smooth_sampler, point, 4u), 1.0, 0.18);
        let seen = 0.25 * dot(clear, in_front) * weights.opacity;
        light += seen * 0.42 * (reaching * sunlight + skylight);
        clear *= mix(vec4f(1.0), vec4f(weights.transmittance), in_front);
    }

    // Adjust the colour of the smoke itself for display, then scale it by its opacity.
    let through = dot(clear, vec4f(0.25));
    let cover = max(1.0 - through, 1e-4);
    return vec4f(cover * tone_map_aces_narkowicz_vec3f(light / cover), through);
}

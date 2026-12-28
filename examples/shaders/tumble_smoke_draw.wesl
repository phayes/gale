//! Blend smoke over the finished tumble scene. Draw a full-canvas triangle with three
//! vertices using `screen_vertex`. Set the source blend factor to `one` and the destination
//! factor to `src-alpha`.

import nibe_gpu::colour::tone_map::tone_map_aces_narkowicz_vec3f;
import nibe_gpu::filtering::dither::bayer_threshold;
import nibe_gpu::light::medium::beer_lambert;
import package::gas_grid::empty_ahead;
import package::smoke_scene::smoke_density;
import package::tumble_scene::{
    TumbleView, near, skylight, smoke_span, smoke_spacing, smoke_thickness, smoke_uv, sun_through_smoke, sunlight
};

@group(0) @binding(0) var<uniform> view: TumbleView;
@group(0) @binding(5) var gas: texture_3d<f32>;
@group(0) @binding(6) var smooth_sampler: sampler;
// Four depth samples per pixel mark where the smoke meets the scene.
@group(0) @binding(7) var scene_depth: texture_depth_multisampled_2d;
// Use `cover_gas` to find where the grid holds smoke.
@group(0) @binding(8) var cover: texture_3d<f32>;

// Draw one triangle large enough to fill the screen.
@vertex
fn screen_vertex(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    return vec4f(f32(index & 1u) * 4.0 - 1.0, f32(index >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

// Return the smoke's colour. Alpha gives the fraction of the background still visible.
@fragment
fn blend_smoke(@builtin(position) position: vec4f) -> @location(0) vec4f {
    // Scale the ray so each step of one unit advances one metre along the camera axis.
    let place = 2.0 * position.xy / vec2f(textureDimensions(scene_depth)) - 1.0;
    let ray = view.forward + place.x * view.right - place.y * view.up;
    let span = smoke_span(view.eye, ray);
    if span.x >= span.y {
        return vec4f(0.0, 0.0, 0.0, 1.0);
    }

    // Convert each depth sample to a distance along the camera axis.
    var hits: vec4f;
    for (var i = 0u; i < 4u; i++) {
        hits[i] = near / max(textureLoad(scene_depth, vec2u(position.xy), i), 1e-6);
    }

    // Stop adding smoke at each sample's own surface depth. This keeps the edges of thin
    // grass blades smooth.
    let ray_length = length(ray);
    let steps = clamp(ceil((span.y - span.x) * ray_length / smoke_spacing), 1.0, 80.0);
    let stride = (span.y - span.x) / steps;
    let start = bayer_threshold(vec2u(position.xy), 4u);
    var light = vec3f(0.0);
    var clear = vec4f(1.0);
    var is_empty = true;
    let uv_step = stride * (smoke_uv(ray) - smoke_uv(vec3f(0.0)));
    for (var i = 0.0; i < steps; i += 1.0) {
        // Jump over empty parts of the grid.
        let depth = span.x + (i + start) * stride;
        if is_empty {
            let ahead = empty_ahead(cover, smooth_sampler, smoke_uv(view.eye + depth * ray), uv_step);
            if ahead > 0.0 {
                i += ceil(ahead) - 1.0;
                continue;
            }
        }
        let in_front = vec4f(vec4f(depth) < hits);
        if all(clear * in_front < vec4f(0.005)) {
            break;
        }
        let point = view.eye + depth * ray;
        let density = smoke_density(gas, smooth_sampler, smoke_uv(point));
        is_empty = density < 0.002;
        if is_empty {
            continue;
        }

        // Approximate scattered light by keeping some sunlight even in thick smoke.
        let weights = beer_lambert(smoke_thickness * density * stride * ray_length);
        let reaching = mix(sun_through_smoke(gas, smooth_sampler, point, 4u), 1.0, 0.18);
        let seen = 0.25 * dot(clear, in_front) * weights.opacity;
        light += seen * 0.42 * (reaching * sunlight + skylight);
        clear *= mix(vec4f(1.0), vec4f(weights.transmittance), in_front);
    }

    // Convert the smoke colour to the display range before multiplying by opacity.
    let through = dot(clear, vec4f(0.25));
    let cover = max(1.0 - through, 1e-4);
    return vec4f(cover * tone_map_aces_narkowicz_vec3f(light / cover), through);
}

//! Draw sea mist around the ship while keeping nearby objects visible. Run `march`
//! at half the canvas width and height, rounding each up. Then run `blend` at full
//! size to add the thin veil and restore detail around ropes and masts. Draw three
//! vertices with `screen_vertex` in each pass.

import nibe_gpu::filtering::dither::bayer_threshold;
import nibe_gpu::light::medium::beer_lambert;
import package::ocean_sky::exposed;
import package::ship_look::{scene, sun_reaches, view};
import package::ship_mist::{bank_depth, bank_span, mist_light, mist_reach, veil_depth};
import package::ship_screen::{block_distance, depth_samples, sample_distance, screen_corner, view_ray};
import package::upsample::enlarge;

// Use the swirls from `bake_curls` to shape the banks. Repeat the texture on all three axes.
@group(0) @binding(13) var detail: texture_3d<f32>;
@group(0) @binding(14) var repeating_sampler: sampler;
// For `blend`, bind the colour and depth textures written by `march`.
@group(0) @binding(16) var mist_colour: texture_2d<f32>;
@group(0) @binding(17) var mist_stop: texture_2d<f32>;

// Take at most 56 samples per ray. Space them farther apart with distance, aiming for
// at least 14 samples where the path through the mist is long enough.
const march_steps = 56u;
const fewest_steps = 14.0;
const march_growth = 0.08;

// Each pair describes the large and small swirls. Widths give the distance between
// repeats in metres. Shifts control how many metres the swirls displace the mist.
const curl_widths = vec2f(170.0, 46.0);
const curl_shifts = vec2f(3.2, 1.1);

struct Mist {
    // RGB gives the light the banks add. Alpha gives the fraction of background light
    // that passes through them.
    @location(0) colour: vec4f,
    // Distance to the scene or the mist limit, whichever is closer, in metres along
    // the camera axis.
    @location(1) stop: f32,
}

@vertex
fn screen_vertex(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    return screen_corner(index);
}

// Estimate how much light the banks block per metre at `point`. Large and small swirls
// move at different speeds, so the banks change shape as they drift. Fade out details
// too small to see between samples spaced `stride` apart.
fn thickness_at(point: vec3f, stride: f32) -> f32 {
    let drift = vec3f(scene.mist_drift.x, 0.0, scene.mist_drift.y);
    let large = textureSampleLevel(detail, repeating_sampler, (point - 0.4 * drift) / curl_widths.x, 0.0).xyz;
    let small = textureSampleLevel(detail, repeating_sampler, (point - 1.7 * drift) / curl_widths.y, 0.0).xyz;
    let shown = curl_shifts * saturate(0.12 * curl_widths / stride);
    let bent = point + shown.x * large + shown.y * small;
    return bank_depth(bent.xz, bent.y, scene.mist_drift, scene.mist);
}

// Follow `ray` towards `stop`, adding light from the sunlit and shaded parts of the banks.
// Alpha tracks how much of the scene behind them remains visible.
fn collect(ray: vec3f, stop: f32, pixel: vec2u) -> vec4f {
    let span = bank_span(view.eye.y, ray.y, stop, scene.mist);
    let ray_length = length(ray);
    let start = bayer_threshold(pixel, 4u);
    let lit = mist_light(ray, 1.0);
    let shaded = mist_light(ray, 0.0);
    var colour = vec3f(0.0);
    var clear = 1.0;
    var depth = span.x;

    // Looking down from above, the ray crosses the banks quickly. Shorten the steps
    // so it still picks up detail.
    let longest = max((span.y - span.x) / fewest_steps, 1.0);
    for (var i = 0u; i < march_steps && depth < span.y && clear > 0.005; i++) {
        let stride = min(max(1.0, min(march_growth * depth, longest)), span.y - depth);
        let point = view.eye + (depth + start * stride) * ray;
        depth += stride;
        let weights = beer_lambert(thickness_at(point, stride) * stride * ray_length);
        if weights.opacity < 1e-4 {
            continue;
        }
        colour += clear * weights.opacity * mix(shaded, lit, sun_reaches(point, vec3f(0.0)));
        clear *= weights.transmittance;
    }
    return vec4f(colour, clear);
}

// Use one line of sight for each 2 × 2 block of pixels in the full-size image.
@fragment
fn march(@builtin(position) position: vec4f) -> Mist {
    let cell = vec2u(position.xy);
    let ray = view_ray(vec2f(2u * cell) + 1.0);
    let stop = min(block_distance(cell), mist_reach);
    return Mist(collect(ray, stop, cell), stop);
}

// Add the mist to the scene. Use `one` for the mist colour and `src-alpha` for the
// scene colour so only the light that passes through the mist remains visible.
@fragment
fn blend(@builtin(position) position: vec4f) -> @location(0) vec4f {
    let ray = view_ray(position.xy);
    let ray_length = length(ray);
    let veil_light = mist_light(ray, 1.0);

    // Use one depth for the whole pixel if all its samples lie within 2% of the first.
    var samples = depth_samples();
    let first = sample_distance(vec2u(position.xy), 0u);
    var is_even = true;
    for (var i = 1u; i < samples; i++) {
        is_even &= abs(sample_distance(vec2u(position.xy), i) - first) < 0.02 * first;
    }
    samples = select(samples, 1u, is_even);
    var mist = vec4f(0.0);
    var traced = vec4f(0.0);
    var traced_stop = 0.0;
    for (var i = 0u; i < samples; i++) {
        // Choose nearby rays that end at about the same depth. If they all missed a thin
        // rope, trace a ray to the rope and reuse it for samples at a similar depth.
        let stop = min(sample_distance(vec2u(position.xy), i), mist_reach);
        let enlarged = enlarge(mist_colour, mist_stop, position.xy, stop);
        var banks = enlarged.colour;
        if !enlarged.is_matched {
            if abs(stop - traced_stop) > 0.05 * stop {
                traced = collect(ray, stop, vec2u(position.xy));
                traced_stop = stop;
            }
            banks = traced;
        }

        // Treat the veil as the layer nearest the camera, which usually looks down on the banks.
        let veil = exp(-veil_depth(view.eye.y, ray.y / ray_length, stop * ray_length, scene.mist));
        mist += vec4f((1.0 - veil) * veil_light + veil * banks.rgb, veil * banks.a);
    }
    mist /= f32(samples);

    // Adjust the brightness of the mist before accounting for how much of the view it covers.
    let cover = 1.0 - mist.a;
    if cover < 1e-3 {
        return vec4f(0.0, 0.0, 0.0, 1.0);
    }
    return vec4f(cover * exposed(mist.rgb / cover).rgb, mist.a);
}

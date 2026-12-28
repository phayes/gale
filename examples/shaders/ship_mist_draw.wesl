//! Draws sea mist over the scene while keeping the ship's outline sharp.
//! Run `march` at half the canvas width and height, rounding each up. Then run `blend`
//! at full resolution. Draw three vertices with `screen_vertex` for each pass.

import nibe_gpu::filtering::dither::bayer_threshold;
import nibe_gpu::light::medium::beer_lambert;
import package::ocean_sky::exposed;
import package::ship_look::{scene, sun_shows, view};
import package::ship_mist::{density_at, mist_light, mist_reach, mist_span, mist_thickness, mist_top};
import package::ship_screen::{block_distance, depth_samples, sample_distance, screen_corner, view_ray};
import package::ship_smoke::SmokeWindow;
import package::upsample::enlarge;

@group(0) @binding(10) var smooth_sampler: sampler;
// The red channel gives the simulated mist density near the ship.
@group(0) @binding(11) var gas: texture_3d<f32>;
// Supply the fine swirls from `bake_curls` and repeat the texture along all three axes.
@group(0) @binding(13) var detail: texture_3d<f32>;
@group(0) @binding(14) var repeating_sampler: sampler;
// For `blend`, bind both outputs of `march` here so each colour has a matching depth.
@group(0) @binding(16) var mist_colour: texture_2d<f32>;
@group(0) @binding(17) var mist_stop: texture_2d<f32>;
@group(0) @binding(20) var<storage, read> window: SmokeWindow;

// Aim for one sample every 1.5 m on short rays. Keep the count between 5 and 16 per ray.
const least_steps = 5.0;
const most_steps = 16.0;
const near_stride = 1.5;

// The swirl pattern repeats every 61 m. Scale its offsets by 0.8 m when sampling the mist.
const curl_width = 61.0;
const curl_shift = 0.8;

// Larger values let the upper mist cast a deeper shadow on the mist below.
const mist_shade = 0.8;

struct Mist {
    // RGB gives the added light. Alpha gives the fraction of background light that gets through.
    @location(0) colour: vec4f,
    // Distance from the camera to the end of the sample path in metres along the camera axis.
    @location(1) stop: f32,
}

@vertex
fn screen_vertex(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    return screen_corner(index);
}

// Add up the light from mist between the camera and `stop` along `ray`.
// Use `cell` to vary where nearby rays check for shadow. Return the colour and
// the fraction of background light that passes through, as in `Mist`.
fn collect(ray: vec3f, stop: f32, cell: vec2u) -> vec4f {
    let span = mist_span(view.eye.y, ray.y, stop);
    if span.x >= span.y {
        return vec4f(0.0, 0.0, 0.0, 1.0);
    }

    // Keep samples close together near the camera and spread them out towards the horizon.
    let ray_length = length(ray);
    let steps = clamp(ceil((span.y - span.x) * ray_length / near_stride), least_steps, most_steps);
    let first = span.x + 12.0;
    let growth = (span.y + 12.0) / first;
    let lit = mist_light(ray, 1.0);
    let shaded = mist_light(ray, 0.0);
    let drift = vec3f(scene.mist_drift.x, 0.0, scene.mist_drift.y);

    // Vary the shadow sample depth between neighbouring pixels to soften bands along the shadow.
    let stagger = bayer_threshold(cell, 4u);
    var colour = vec3f(0.0);
    var clear = 1.0;
    var depth = span.x;
    for (var i = 1.0; i <= steps && clear > 0.01; i += 1.0) {
        let next = first * pow(growth, i / steps) - 12.0;
        let stride = (next - depth) * ray_length;
        var point = view.eye + 0.5 * (depth + next) * ray;
        let in_shade = view.eye + mix(depth, next, stagger) * ray;
        depth = next;

        // Fade out fine swirls when the samples are too far apart to show them.
        let curl = textureSampleLevel(detail, repeating_sampler, (point - drift) / curl_width, 0.0).xyz;
        point += curl_shift * saturate(4.0 / stride) * curl;
        let density = scene.mist * density_at(&window, gas, smooth_sampler, point, scene.mist_drift);
        let weights = beer_lambert(mist_thickness * density * stride);
        if weights.opacity < 0.002 {
            continue;
        }

        // Account for shadows cast by both the ship and the mist overhead.
        let above = max(mist_top - point.y, 0.0) * density;
        let sunny = beer_lambert(mist_shade * mist_thickness * above).transmittance * sun_shows(in_shade);
        colour += clear * weights.opacity * mix(shaded, lit, sunny);
        clear *= weights.transmittance;
    }
    return vec4f(colour, clear);
}

// Trace a single ray through the centre of each 2 × 2 block of pixels.
@fragment
fn march(@builtin(position) position: vec4f) -> Mist {
    let cell = vec2u(position.xy);
    let ray = view_ray(vec2f(2u * cell) + 1.0);
    let stop = min(block_distance(cell), mist_reach);
    return Mist(collect(ray, stop, cell), stop);
}

// Estimate the mist in front of a surface at depth `stop` using nearby rays that ended
// at similar depths. Trace this pixel's own ray if none match, as can happen on thin objects.
fn mist_before(ray: vec3f, stop: f32, pixel: vec2f) -> vec4f {
    let enlarged = enlarge(mist_colour, mist_stop, pixel, stop);
    if enlarged.is_matched {
        return enlarged.colour;
    }
    return collect(ray, stop, vec2u(pixel));
}

// Draw mist over each pixel. Set the source colour factor to `one` and the destination
// factor to `src-alpha` to dim the background by the amount of light the mist blocks.
@fragment
fn blend(@builtin(position) position: vec4f) -> @location(0) vec4f {
    // At an outline, one pixel can include both the ship and the sea behind it.
    // Find both depths so each gets the right amount of mist.
    let ray = view_ray(position.xy);
    var near = mist_reach;
    var far = 0.0;
    var total = 0.0;
    let samples = depth_samples();
    for (var i = 0u; i < samples; i++) {
        let stop = min(sample_distance(vec2u(position.xy), i), mist_reach);
        near = min(near, stop);
        far = max(far, stop);
        total += stop;
    }

    // Leave the pixel unchanged if even the longest ray misses the mist.
    let span = mist_span(view.eye.y, ray.y, far);
    if span.x >= span.y {
        return vec4f(0.0, 0.0, 0.0, 1.0);
    }
    var mist = mist_before(ray, far, position.xy);
    if far - near > 0.02 * far {
        let share = saturate((total / f32(samples) - near) / (far - near));
        mist = mix(mist_before(ray, near, position.xy), mist, share);
    }

    // Undo the opacity weighting before adjusting brightness, then restore it for blending.
    let cover = 1.0 - mist.a;
    if cover < 1e-3 {
        return vec4f(0.0, 0.0, 0.0, 1.0);
    }
    return vec4f(cover * exposed(mist.rgb / cover).rgb, mist.a);
}

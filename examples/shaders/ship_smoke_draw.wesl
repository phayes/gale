//! Draw cannon smoke over the finished scene in two passes. Run `march` at half the canvas
//! width and height, rounding each up. Run `blend` at full size. In each pass, draw three
//! vertices with `screen_vertex`.

import nibe_gpu::filtering::dither::bayer_threshold;
import nibe_gpu::geom::box::box_ray_interval_3d;
import nibe_gpu::light::medium::beer_lambert;
import package::fire_scene::glow;
import package::gas_grid::empty_ahead;
import package::ocean_scene::view_angle;
import package::ocean_sky::{exposed, in_haze};
import package::ship_look::{scene, view};
import package::ship_smoke::{SmokeWindow, least_smoke, smoke_spacing, smoke_thickness, window_box, window_uv};
import package::smoke_scene::smoke_fade;
import package::upsample::enlarge;

@group(0) @binding(10) var smooth_sampler: sampler;
@group(0) @binding(11) var gas: texture_3d<f32>;
@group(0) @binding(12) var light: texture_3d<f32>;
// Use the curl texture from `bake_curls` with a sampler that repeats on all three axes.
@group(0) @binding(13) var detail: texture_3d<f32>;
@group(0) @binding(14) var repeating_sampler: sampler;
// Multisampled depth of the scene before adding smoke.
@group(0) @binding(15) var scene_depth: texture_depth_multisampled_2d;
// Bind the colour and stopping depth from `march` here for `blend`.
@group(0) @binding(16) var smoke_colour: texture_2d<f32>;
@group(0) @binding(17) var smoke_stop: texture_2d<f32>;
// Use `cover_gas` to find where the grid holds smoke.
@group(0) @binding(18) var cover: texture_3d<f32>;
@group(0) @binding(20) var<storage, read> window: SmokeWindow;

// Maximum samples per ray through the smoke.
const march_steps = 110.0;
// Width of one repeat of the curl pattern and the scale of its displacement, both in metres.
const detail_width = 26.0;
const detail_shift = 0.7;
// Camera near plane in metres. Match `ocean_camera.wesl`.
const near_plane = 0.3;

struct Smoke {
    // RGB stores light from the smoke. Alpha is the fraction of background light that gets through.
    @location(0) colour: vec4f,
    // Depth where sampling stopped, in metres along the camera axis. Zero means the ray
    // missed the grid.
    @location(1) stop: f32,
}

// Draw one triangle large enough to fill the screen.
@vertex
fn screen_vertex(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    return vec4f(f32(index & 1u) * 4.0 - 1.0, f32(index >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

// Return the viewing direction through a full-size pixel. One unit along this ray advances
// one metre along the camera axis.
fn view_ray(pixel: vec2f) -> vec3f {
    let place = pixel / vec2f(textureDimensions(scene_depth)) * 2.0 - 1.0;
    let top = tan(0.5 * view_angle);
    return top * (scene.aspect * place.x * view.axes[0] - place.y * view.axes[1]) - view.axes[2];
}

// Return the entry and exit depths of the ray through the grid. A miss puts entry after exit.
fn smoke_span(ray: vec3f) -> vec2f {
    return box_ray_interval_3d(window_box(&window), view.eye, ray, 0.0, 1000.0);
}

// Convert one depth sample to metres along the camera axis.
fn sample_distance(pixel: vec2u, index: u32) -> f32 {
    let place = min(pixel, textureDimensions(scene_depth) - 1u);
    return near_plane / max(textureLoad(scene_depth, place, index), 1e-6);
}

// Sample the smoke along one ray per 2 × 2 block of pixels.
@fragment
fn march(@builtin(position) position: vec4f) -> Smoke {
    let cell = vec2u(position.xy);
    let block = 2u * cell;
    let ray = view_ray(vec2f(block) + 1.0);
    let span = smoke_span(ray);
    if span.x >= span.y {
        return Smoke(vec4f(0.0, 0.0, 0.0, 1.0), 0.0);
    }

    // Alternate between the nearest and farthest depths in a checkerboard. At the edge of
    // a mast or rope, `blend` can then use rays that stop at it and rays that pass behind it.
    var range = vec2f(1e6, 0.0);
    for (var i = 0u; i < 4u; i++) {
        for (var j = 0u; j < textureNumSamples(scene_depth); j++) {
            let hit = sample_distance(block + vec2u(i & 1u, i >> 1u), j);
            range = vec2f(min(range.x, hit), max(range.y, hit));
        }
    }
    let hit = select(range.y, range.x, ((cell.x + cell.y) & 1u) == 0u);
    let stop = clamp(hit, span.x, span.y);
    return Smoke(collect(ray, span.x, stop, cell), stop);
}

// Sum the light from the smoke between `near` and `far`. Alpha gives the fraction of light
// that passes through from behind.
fn collect(ray: vec3f, near: f32, far: f32, pixel: vec2u) -> vec4f {
    if near >= far {
        return vec4f(0.0, 0.0, 0.0, 1.0);
    }

    // Stagger the first sample across pixels to hide bands in the smoke.
    let ray_length = length(ray);
    let steps = clamp(ceil(1.4 * (far - near) * ray_length / smoke_spacing), 1.0, march_steps);
    let stride = (far - near) / steps;
    let start = bayer_threshold(pixel, 4u);
    var sum = vec3f(0.0);
    var clear = 1.0;
    var is_empty = true;
    let uv_step = stride * (window_uv(&window, ray) - window_uv(&window, vec3f(0.0)));
    for (var i = 0.0; i < steps && clear > 0.005; i += 1.0) {
        // Jump over empty parts of the grid.
        let point = view.eye + (near + (i + start) * stride) * ray;
        let uv = window_uv(&window, point);
        if is_empty {
            let ahead = empty_ahead(cover, smooth_sampler, uv, uv_step);
            if ahead > 0.0 {
                i += ceil(ahead) - 1.0;
                continue;
            }
        }

        // Skip nearly empty cells. The curls shift the sample by only about one cell.
        is_empty = textureSampleLevel(gas, smooth_sampler, uv, 0.0).x < least_smoke;
        if is_empty {
            continue;
        }

        // Move the curl pattern with the wind so the fine detail follows the cloud.
        let tile = (point - window.carried) / detail_width;
        let shift = detail_shift * textureSampleLevel(detail, repeating_sampler, tile, 0.0).xyz;
        let bent = window_uv(&window, point + shift);
        let content = textureSampleLevel(gas, smooth_sampler, bent, 0.0);
        let density = content.x * smoke_fade(bent);
        let weights = beer_lambert(smoke_thickness * density * stride * ray_length);
        let reaching = textureSampleLevel(light, smooth_sampler, uv, 0.0).rgb;

        // Hot gas glows. As it cools, scattered light gives the smoke its pale colour.
        let heating = content.y;
        let own = 14.0 * glow(heating);
        let white = 1.0 - smoothstep(500.0, 1300.0, heating);
        sum += clear * weights.opacity * (own + white * reaching);
        clear *= weights.transmittance;
    }
    return vec4f(sum, clear);
}

// Blend smoke over the scene. Use `one` for the source colour and `src-alpha` for the destination.
@fragment
fn blend(@builtin(position) position: vec4f) -> @location(0) vec4f {
    const nothing = vec4f(0.0, 0.0, 0.0, 1.0);
    let ray = view_ray(position.xy);
    let span = smoke_span(ray);
    if span.x >= span.y || is_clear(position.xy) {
        return nothing;
    }

    // For each depth sample, favour nearby rays that stopped at a similar depth.
    let samples = textureNumSamples(scene_depth);
    var smoke = vec4f(0.0);
    var unmatched = 0.0;
    var unmatched_stop = span.y;
    for (var i = 0u; i < samples; i++) {
        let hit = sample_distance(vec2u(position.xy), i);
        let stop = min(hit, span.y);
        if stop <= span.x {
            smoke += nothing;
            continue;
        }
        let enlarged = enlarge(smoke_colour, smoke_stop, position.xy, stop);
        if enlarged.is_matched {
            smoke += enlarged.colour;
        } else {
            unmatched += 1.0;
            unmatched_stop = min(unmatched_stop, stop);
        }
    }

    // If nearby rays missed a thin object, trace one more ray up to the nearest unmatched depth.
    if unmatched > 0.0 {
        smoke += unmatched * collect(ray, span.x, unmatched_stop, vec2u(position.xy));
    }
    smoke /= f32(samples);

    // Apply haze and exposure to the smoke colour before scaling it by opacity.
    let cover = 1.0 - smoke.a;
    if cover < 1e-3 {
        return nothing;
    }
    let distance = 0.5 * (span.x + span.y) * length(ray);

    // Mix a little light between colour channels to whiten the centre of bright flashes.
    const spill = mat3x3f(
        0.930, 0.060, 0.020,
        0.045, 0.900, 0.030,
        0.025, 0.050, 0.950,
    );
    let seen = in_haze(spill * smoke.rgb / cover, -normalize(ray), distance, scene.storm);
    return vec4f(cover * exposed(seen).rgb, smoke.a);
}

// Return true if all four nearby rays let more than 99.9% of the background light through.
fn is_clear(pixel: vec2f) -> bool {
    let last = vec2i(textureDimensions(smoke_colour)) - 1;
    let first = vec2i(floor(0.5 * pixel - 0.5));
    var least = 1.0;
    for (var i = 0; i < 4; i++) {
        let block = clamp(first + vec2i(i & 1, i >> 1u), vec2i(0), last);
        least = min(least, textureLoad(smoke_colour, block, 0).a);
    }
    return least > 0.999;
}

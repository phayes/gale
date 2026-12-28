//! Draw smoke in front of the ball, ground and sky. First run `march` at half the
//! canvas width and height. Pass both outputs to `paint` at full size so the ball
//! keeps a sharp outline. Draw three vertices with `screen_vertex` for each pass.

import nibe_gpu::colour::tone_map::tone_map_aces_narkowicz_vec3f;
import nibe_gpu::filtering::dither::bayer_threshold;
import nibe_gpu::geom::sphere::sphere_ray_interval;
import nibe_gpu::light::medium::{beer_lambert, henyey_greenstein};
import nibe_gpu::noise::gradient::gradient_noise_2d;
import package::gas_grid::empty_ahead;
import package::smoke_scene::{SmokeView, ball_shadow, grid_span, grid_uv, smoke_density, sun};
import package::upsample::enlarge;

@group(0) @binding(0) var<uniform> view: SmokeView;
@group(0) @binding(1) var smooth_sampler: sampler;
@group(0) @binding(2) var gas: texture_3d<f32>;
// Read the fractions of sunlight and skylight from red and green in `light_smoke`'s output.
@group(0) @binding(3) var light: texture_3d<f32>;
// Sample the curl pattern from `bake_curls` with linear filtering and repeat on all axes.
@group(0) @binding(4) var detail: texture_3d<f32>;
@group(0) @binding(5) var repeating_sampler: sampler;
// Use `cover_gas` to find where the grid holds smoke.
@group(0) @binding(6) var cover: texture_3d<f32>;
// Bind the colour and depth outputs of `march` here for `paint`.
@group(0) @binding(7) var smoke_colour: texture_2d<f32>;
@group(0) @binding(8) var smoke_stop: texture_2d<f32>;

// Limit the work per ray even when it crosses the whole plume.
const march_steps = 96u;
// Repeat the curl pattern every `detail_width` metres along each axis.
const detail_width = 1.6;
// Limit the view to this many metres along the camera's forward axis.
const horizon = 200.0;

const sunlight = vec3f(3.4, 2.75, 2.0);
const skylight = vec3f(0.30, 0.42, 0.60);

struct Smoke {
    // RGB gives the light from the smoke. Alpha gives the share of background light
    // that passes through it, so 1 means clear air.
    @location(0) colour: vec4f,
    // Depth in metres along the camera axis, clamped to the ray's interval inside the
    // box. Zero marks a miss.
    @location(1) stop: f32,
}

// Generate one triangle large enough to cover the canvas.
@vertex
fn screen_vertex(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    return vec4f(f32(index & 1u) * 4.0 - 1.0, f32(index >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

// Return the ray through `place`, from (0, 0) at the top left to (1, 1) at the
// bottom right. Scaling this vector by `t` moves `t` metres forward along the
// camera axis, even for rays near the edges.
fn view_ray(place: vec2f) -> vec3f {
    return view.forward + (2.0 * place.x - 1.0) * view.right + (1.0 - 2.0 * place.y) * view.up;
}

// Return the ground depth along the camera axis, capped at `horizon`.
// Horizontal and upward rays also use `horizon`.
fn ground_hit(ray: vec3f) -> f32 {
    return min(view.eye.y / max(-ray.y, 1e-6), horizon);
}

// Return the depths where the ray enters and leaves the ball. Entry exceeds exit
// when the ball is hidden or the ray misses.
fn ball_span(ray: vec3f) -> vec2f {
    if view.ball_radius <= 0.0 {
        return vec2f(1.0, 0.0);
    }
    return sphere_ray_interval(view.ball, view.ball_radius, view.eye, ray, 0.0, horizon);
}

// Sample the smoke once per 2 × 2 block of pixels, stopping at the first solid surface.
@fragment
fn march(@builtin(position) position: vec4f) -> Smoke {
    let ray = view_ray(position.xy / vec2f(half_size()));
    let ball = ball_span(ray);
    let hit = select(ground_hit(ray), ball.x, ball.x < ball.y);
    let span = grid_span(view, gas, view.eye, ray, horizon);
    if span.x >= span.y {
        return Smoke(vec4f(0.0, 0.0, 0.0, 1.0), 0.0);
    }
    return Smoke(collect(ray, span.x, min(span.y, hit), vec2u(position.xy)), clamp(hit, span.x, span.y));
}

// Recover half the canvas width and height in pixels from the camera settings.
fn half_size() -> vec2f {
    return vec2f(length(view.right), length(view.up)) / view.pixel;
}

// Return the light from smoke between depths `near` and `far` in RGB. Alpha is
// the fraction of light still visible from behind that stretch of smoke.
fn collect(ray: vec3f, near: f32, far: f32, pixel: vec2u) -> vec4f {
    if near >= far {
        return vec4f(0.0, 0.0, 0.0, 1.0);
    }

    // Aim for one sample per cell width. Stagger the first sample across neighbouring
    // pixels to hide bands between layers of samples.
    let ray_length = length(ray);
    let steps = clamp(ceil((far - near) * ray_length / view.spacing), 1.0, f32(march_steps));
    let stride = (far - near) / steps;
    let start = bayer_threshold(pixel, 4u);

    // Smoke looks brighter towards the sun. Give that directional glow a 20% share and
    // scatter the remaining 80% evenly to mimic light bouncing many times. Multiplying
    // by 4π gives even scattering a brightness of 1.
    let phase = 0.8 + 0.2 * 12.566371 * henyey_greenstein(dot(ray, sun) / ray_length, 0.5);

    var colour = vec3f(0.0);
    var clear = 1.0;
    var is_empty = true;
    let uv_step = stride * (grid_uv(view, gas, ray) - grid_uv(view, gas, vec3f(0.0)));
    for (var i = 0.0; i < steps && clear > 0.005; i += 1.0) {
        // Jump over empty parts of the grid.
        let point = view.eye + (near + (i + start) * stride) * ray;
        if is_empty {
            let ahead = empty_ahead(cover, smooth_sampler, grid_uv(view, gas, point), uv_step);
            if ahead > 0.0 {
                i += ceil(ahead) - 1.0;
                continue;
            }
        }

        // Shift the density lookup to show curls smaller than a simulation cell.
        let tile = (point - vec3f(0.0, view.detail_rise, 0.0)) / detail_width;
        let shift = view.detail * view.spacing * textureSampleLevel(detail, repeating_sampler, tile, 0.0).xyz;
        let density = smoke_density(gas, smooth_sampler, grid_uv(view, gas, point + shift));
        is_empty = density < 0.002;
        if is_empty {
            continue;
        }

        let weights = beer_lambert(view.thickness * density * stride * ray_length);
        let reaching = textureSampleLevel(light, smooth_sampler, grid_uv(view, gas, point), 0.0).xy;
        colour += clear * weights.opacity * 0.42 * (phase * reaching.x * sunlight + reaching.y * skylight);
        clear *= weights.transmittance;
    }
    return vec4f(colour, clear);
}

// Combine the smoke with the visible surfaces at full canvas resolution.
@fragment
fn paint(@builtin(position) position: vec4f) -> @location(0) vec4f {
    let ray = view_ray(position.xy / (2.0 * half_size()));
    let span = grid_span(view, gas, view.eye, ray, horizon);

    // Estimate the fraction of this pixel inside the ball's outline.
    let nearest = max(dot(view.ball - view.eye, ray) / dot(ray, ray), 0.01);
    let gap = distance(view.eye + nearest * ray, view.ball) - view.ball_radius;
    let covered = select(0.0, saturate(0.5 - gap / (view.pixel * nearest)), view.ball_radius > 0.0);

    // At the edge, blend the view through smoke up to the ball with the view past it.
    var colour = vec3f(0.0);
    if covered < 1.0 {
        let hit = ground_hit(ray);
        colour = through_smoke(background(ray, hit), ray, hit, span, position.xy);
    }
    if covered > 0.0 {
        let ball = ball_span(ray);
        let hit = select(nearest, ball.x, ball.x < ball.y);
        colour = mix(colour, through_smoke(ball_colour(view.eye + hit * ray), ray, hit, span, position.xy), covered);
    }
    return vec4f(tone_map_aces_narkowicz_vec3f(colour), 1.0);
}

// Return the colour of `behind` seen through the smoke up to depth `hit`.
fn through_smoke(behind: vec3f, ray: vec3f, hit: f32, span: vec2f, pixel: vec2f) -> vec3f {
    if span.x >= span.y || hit <= span.x {
        return behind;
    }

    // Give more weight to nearby samples that stopped at a similar depth. This keeps
    // smoke behind the ball from spilling over its outline.
    let stop = min(hit, span.y);
    let enlarged = enlarge(smoke_colour, smoke_stop, pixel, stop);

    // Sample this pixel directly if all four neighbours stopped too far from its depth.
    var smoke = enlarged.colour;
    if !enlarged.is_matched {
        smoke = collect(ray, span.x, stop, vec2u(pixel));
    }
    return smoke.rgb + smoke.a * behind;
}

// Return the fraction of direct sunlight that reaches `point` through the plume.
fn smoke_shadow(point: vec3f) -> f32 {
    let span = grid_span(view, gas, point, sun, 100.0);
    if span.x >= span.y {
        return 1.0;
    }
    const steps = 20u;
    let stride = (span.y - span.x) / f32(steps);
    var sum = 0.0;
    for (var i = 0u; i < steps; i++) {
        let place = point + (span.x + (f32(i) + 0.5) * stride) * sun;
        sum += smoke_density(gas, smooth_sampler, grid_uv(view, gas, place));
    }
    return beer_lambert(view.thickness * sum * stride).transmittance;
}

// Return the sky colour along `ray`, including the glow around the sun.
fn sky(ray: vec3f) -> vec3f {
    let direction = normalize(ray);
    let low = pow(1.0 - saturate(direction.y), 4.0);
    let glow = pow(max(dot(direction, sun), 0.0), 8.0);
    return mix(vec3f(0.035, 0.075, 0.15), vec3f(0.22, 0.27, 0.32), low) + 0.12 * glow * sunlight;
}

// Shade the ground at depth `hit` or show the sky at the horizon and beyond.
fn background(ray: vec3f, hit: f32) -> vec3f {
    let haze = sky(vec3f(ray.x, 0.0, ray.z));
    if hit >= horizon {
        return sky(ray);
    }
    let point = view.eye + hit * ray;

    // Reduce skylight where the ball blocks the view of the sky.
    let to_ball = view.ball - point;
    let hidden = view.ball_radius * view.ball_radius * max(to_ball.y, 0.0) / pow(dot(to_ball, to_ball), 1.5);
    let open_sky = 1.0 - saturate(hidden);

    let mottle = gradient_noise_2d(2.0 * point.xz, 1u) + 0.5 * gradient_noise_2d(7.0 * point.xz, 2u);
    let ground = vec3f(0.13, 0.125, 0.105) * (1.0 + 0.25 * mottle);
    let sunny = sun.y * ball_shadow(view, point) * smoke_shadow(point);
    let lit = ground * (sunny * sunlight + open_sky * skylight);
    return mix(haze, lit, exp(-hit * length(ray) / 30.0));
}

// Shade the ball at `point` with direct sunlight, skylight and reflected ground light.
fn ball_colour(point: vec3f) -> vec3f {
    let normal = normalize(point - view.ball);
    let sunny = max(dot(normal, sun), 0.0);
    var shadow = 1.0;
    if sunny > 0.0 {
        shadow = smoke_shadow(point + 0.02 * normal);
    }

    // Blend from warm ground light underneath to cool skylight on top.
    let around = mix(vec3f(0.12, 0.11, 0.09), skylight, 0.5 + 0.5 * normal.y);
    return vec3f(0.62, 0.17, 0.05) * (sunny * shadow * sunlight + around);
}

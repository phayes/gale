//! Draw fire and smoke around a ball at dusk. Run `march` at half the canvas width and
//! height. Give both outputs to `paint` at full size to keep the ball's outline sharp
//! against the ground and sky. Each pass draws three vertices with `screen_vertex`.

import nibe_gpu::colour::tone_map::tone_map_aces_narkowicz_vec3f;
import nibe_gpu::filtering::dither::bayer_threshold;
import nibe_gpu::geom::sphere::sphere_ray_interval;
import nibe_gpu::light::medium::beer_lambert;
import nibe_gpu::noise::gradient::gradient_noise_2d;
import package::fire_scene::{Lamp, glow, ground_uv, lamp_light, lamp_total};
import package::gas_grid::empty_ahead;
import package::smoke_scene::{SmokeView, grid_span, grid_uv, smoke_fade};
import package::upsample::enlarge;

@group(0) @binding(0) var<uniform> view: SmokeView;
@group(0) @binding(1) var smooth_sampler: sampler;
@group(0) @binding(2) var gas: texture_3d<f32>;
// `light_fire` stores firelight in RGB and the fraction of skylight that gets through in
// alpha.
@group(0) @binding(3) var light: texture_3d<f32>;
// Use linear filtering for the curls from `bake_curls`. Repeat the pattern along all
// three axes.
@group(0) @binding(4) var detail: texture_3d<f32>;
@group(0) @binding(5) var repeating_sampler: sampler;
// Use `cover_gas` to find where the grid holds gas.
@group(0) @binding(6) var cover: texture_3d<f32>;
// Use the lamps from `gather` to light the ball, and `light_ground` for the ground.
@group(0) @binding(7) var<storage, read> lamps: array<Lamp, lamp_total>;
@group(0) @binding(8) var ground_light: texture_2d<f32>;
// For `paint`, bind the colour from `march` first and its stopping depth second.
@group(0) @binding(9) var smoke_colour: texture_2d<f32>;
@group(0) @binding(10) var smoke_stop: texture_2d<f32>;

// Maximum number of samples along one ray through the fire.
const march_steps = 128u;
// Width in metres of one repeat of the curl pattern on each axis.
const detail_width = 3.2;
// Farthest visible depth in metres, measured straight ahead from the camera.
const horizon = 300.0;

// `skylight` gives the evening sky colour. `smoke_white` is the fraction of light the
// smoke scatters instead of absorbing.
const skylight = vec3f(0.050, 0.070, 0.115);
const smoke_white = 0.35;

struct Smoke {
    // RGB holds the light from fire and smoke. Alpha is the fraction of background light
    // that gets through. A value of 1 means clear air.
    @location(0) colour: vec4f,
    // Stopping depth in metres along the camera axis. Keep it between the entry and exit
    // depths of the box. Zero means the ray missed the box.
    @location(1) stop: f32,
}

// Cover the whole canvas with one triangle.
@vertex
fn screen_vertex(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    return vec4f(f32(index & 1u) * 4.0 - 1.0, f32(index >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

// Find the ray from the camera through `place`. Canvas coordinates run from (0, 0) at the
// top left to (1, 1) at the bottom right. Multiplying the ray by `t` gives a displacement
// of `t` metres along the camera axis, even at the edges.
fn view_ray(place: vec2f) -> vec3f {
    return view.forward + (2.0 * place.x - 1.0) * view.right + (1.0 - 2.0 * place.y) * view.up;
}

// Find the depth of the ground along the camera axis. Use `horizon` for more distant
// ground and for rays that point level or up.
fn ground_hit(ray: vec3f) -> f32 {
    return min(view.eye.y / max(-ray.y, 1e-6), horizon);
}

// Find the entry and exit depths through the ball. If the ball is hidden or the ray
// misses it, the first depth is greater than the second.
fn ball_span(ray: vec3f) -> vec2f {
    if view.ball_radius <= 0.0 {
        return vec2f(1.0, 0.0);
    }
    return sphere_ray_interval(view.ball, view.ball_radius, view.eye, ray, 0.0, horizon);
}

// Trace one ray per 2 × 2 block of pixels. Stop at the ball or the ground.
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

// Find half the canvas width and height in pixels from the camera's field of view and
// pixel size.
fn half_size() -> vec2f {
    return vec2f(length(view.right), length(view.up)) / view.pixel;
}

// Add up the light from fire and smoke between `near` and `far` in RGB. Alpha tells how
// much light gets through from farther away.
fn collect(ray: vec3f, near: f32, far: f32, pixel: vec2u) -> vec4f {
    if near >= far {
        return vec4f(0.0, 0.0, 0.0, 1.0);
    }

    // Aim for two samples per cell width to capture sharp flame edges. Vary the first
    // sample across neighbouring pixels so the layers don't show up as bands.
    let ray_length = length(ray);
    let steps = clamp(ceil(2.0 * (far - near) * ray_length / view.spacing), 1.0, f32(march_steps));
    let stride = (far - near) / steps;
    let start = bayer_threshold(pixel, 4u);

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

        // Move the sample point slightly to draw curls finer than one grid cell.
        let tile = (point - vec3f(0.0, view.detail_rise, 0.0)) / detail_width;
        let shift = view.detail * view.spacing * textureSampleLevel(detail, repeating_sampler, tile, 0.0).xyz;
        let uv = grid_uv(view, gas, point + shift);
        let content = textureSampleLevel(gas, smooth_sampler, uv, 0.0);
        let density = content.x * smoke_fade(uv);
        is_empty = density < 0.002;
        if is_empty {
            continue;
        }

        // Hot smoke glows and also scatters firelight and skylight. Divide the incoming
        // firelight by 4π (about 12.57) to spread it evenly in all directions.
        let weights = beer_lambert(view.thickness * density * stride * ray_length);
        let reaching = textureSampleLevel(light, smooth_sampler, grid_uv(view, gas, point), 0.0);
        let scattered = smoke_white * (reaching.rgb / 12.566371 + reaching.a * skylight);
        let own = glow(content.y);
        colour += clear * weights.opacity * (own + scattered);
        clear *= weights.transmittance;
    }
    return vec4f(colour, clear);
}

// Draw each canvas pixel with the fire and smoke in front of the ball, ground or sky.
@fragment
fn paint(@builtin(position) position: vec4f) -> @location(0) vec4f {
    let ray = view_ray(position.xy / (2.0 * half_size()));
    let span = grid_span(view, gas, view.eye, ray, horizon);

    // Estimate how much of this pixel the ball covers.
    let nearest = max(dot(view.ball - view.eye, ray) / dot(ray, ray), 0.01);
    let gap = distance(view.eye + nearest * ray, view.ball) - view.ball_radius;
    let covered = select(0.0, saturate(0.5 - gap / (view.pixel * nearest)), view.ball_radius > 0.0);

    // At the outline, mix two views. One stops at the ball and the other looks past it
    // through more smoke.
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

    // Mix a little light between colour channels so bright orange shifts towards yellow
    // as it does in a photograph.
    const spill = mat3x3f(
        0.930, 0.060, 0.020,
        0.045, 0.900, 0.030,
        0.025, 0.050, 0.950,
    );
    return vec4f(tone_map_aces_narkowicz_vec3f(spill * colour), 1.0);
}

// Show `behind` through the fire and smoke between the camera and depth `hit`.
fn through_smoke(behind: vec3f, ray: vec3f, hit: f32, span: vec2f, pixel: vec2f) -> vec3f {
    if span.x >= span.y || hit <= span.x {
        return behind;
    }

    // Prefer nearby samples that end at about the same depth. This keeps smoke behind the
    // ball from appearing in front of it.
    let stop = min(hit, span.y);
    let enlarged = enlarge(smoke_colour, smoke_stop, pixel, stop);

    // Trace a new ray for this pixel if none of the four neighbours ended close enough to
    // its depth.
    var smoke = enlarged.colour;
    if !enlarged.is_matched {
        smoke = collect(ray, span.x, stop, vec2u(pixel));
    }
    return smoke.rgb + smoke.a * behind;
}

// Find how much light the lamps cast on `point`. The unit vector `normal` points out from
// the surface.
fn firelight(point: vec3f, normal: vec3f) -> vec3f {
    var sum = vec3f(0.0);
    for (var i = 0u; i < lamp_total; i++) {
        sum += lamp_light(lamps[i], point, normal);
    }
    return sum;
}

// Find the colour of the dusk sky in the direction of `ray`.
fn sky(ray: vec3f) -> vec3f {
    let low = pow(1.0 - saturate(normalize(ray).y), 6.0);
    return mix(vec3f(0.018, 0.028, 0.060), vec3f(0.16, 0.10, 0.10), low);
}

// Draw the ground at depth `hit`. At `horizon` and beyond, show the sky.
fn background(ray: vec3f, hit: f32) -> vec3f {
    if hit >= horizon {
        return sky(ray);
    }
    let point = view.eye + hit * ray;
    let mottle = gradient_noise_2d(point.xz, 1u) + 0.5 * gradient_noise_2d(4.0 * point.xz, 2u);
    let ground = vec3f(0.21, 0.19, 0.16) * (1.0 + 0.3 * mottle);

    // Reduce skylight on the ground beneath the ball.
    let to_ball = view.ball - point;
    let hidden = view.ball_radius * view.ball_radius * max(to_ball.y, 0.0) / pow(dot(to_ball, to_ball), 1.5);
    let warm = textureSampleLevel(ground_light, smooth_sampler, ground_uv(point.xz), 0.0).rgb;
    let lit = ground * (warm / 3.1415927 + (1.0 - saturate(hidden)) * skylight);
    return mix(sky(vec3f(ray.x, 0.0, ray.z)), lit, exp(-hit * length(ray) / 90.0));
}

// Light the ball at `point` with the lamps and the evening sky.
fn ball_colour(point: vec3f) -> vec3f {
    let normal = normalize(point - view.ball);
    return vec3f(0.35, 0.36, 0.38) * (firelight(point, normal) / 3.1415927 + (0.6 + 0.4 * normal.y) * skylight);
}

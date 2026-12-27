//! Draw sunlit ground mist around a walker. Run `march` at half the canvas width and
//! height. Feed both outputs to `paint` at full resolution to keep the walker's outline
//! sharp. Each pass draws three vertices with `screen_vertex`.

import nibe_gpu::colour::tone_map::tone_map_aces_narkowicz_vec3f;
import nibe_gpu::filtering::dither::bayer_threshold;
import nibe_gpu::geom::segment::segment_closest_parameters_3d;
import nibe_gpu::light::medium::{beer_lambert, henyey_greenstein};
import nibe_gpu::noise::gradient::gradient_noise_2d;
import package::mist_scene::{MistView, density_at, grid_share, grid_uv, ground_at, sun, walker_grad};
import package::upsample::enlarge;

@group(0) @binding(0) var<uniform> view: MistView;
@group(0) @binding(1) var smooth_sampler: sampler;
@group(0) @binding(2) var mist: texture_3d<f32>;
// Use `bake_curls` output with a linear sampler that repeats along all three axes.
@group(0) @binding(3) var curls: texture_3d<f32>;
@group(0) @binding(4) var repeating_sampler: sampler;
// The red channel from `light_mist` gives the fraction of sunlight reaching each point.
@group(0) @binding(5) var light: texture_3d<f32>;
// Supply both `march` outputs to `paint` in colour then depth order.
@group(0) @binding(6) var mist_colour: texture_2d<f32>;
@group(0) @binding(7) var mist_stop: texture_2d<f32>;

// Cap the sample count for long views through the mist.
const march_steps = 96u;
// Distance in metres before the swirl pattern repeats on each axis.
const curl_width = 2.7;
// Maximum depth in metres measured along the camera's forward direction.
const horizon = 120.0;
// Bounds on terrain height in metres from `ground_at`.
const lowest_ground = -0.32;
const highest_ground = 0.32;
// Upper bound on the terrain's rise per metre of horizontal travel.
const steepest = 0.12;

const pi = 3.14159265;
// Direct light reflected by a flat white surface facing the sun.
const sunlight = vec3f(1.05, 0.62, 0.32);
const skylight = vec3f(0.10, 0.145, 0.21);

struct Mist {
    // RGB records the light scattered towards the camera. Alpha is the fraction of
    // background light still visible, with 1 for clear air.
    @location(0) colour: vec4f,
    // Distance forward in metres to the end of the ray, measured along the camera axis.
    @location(1) stop: f32,
}

// Cover the whole canvas with a single triangle.
@vertex
fn screen_vertex(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    return vec4f(f32(index & 1u) * 4.0 - 1.0, f32(index >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

// Return the viewing direction through `place`, from (0, 0) at top left to (1, 1) at
// bottom right. Each unit step along this vector advances one metre along the camera
// axis, even at the corners.
fn view_ray(place: vec2f) -> vec3f {
    return view.forward + (2.0 * place.x - 1.0) * view.right + (1.0 - 2.0 * place.y) * view.up;
}

// Return half the canvas dimensions in pixels using the size of one pixel at unit depth.
fn half_size() -> vec2f {
    return vec2f(length(view.right), length(view.up)) / view.pixel;
}

// Estimate where the ray reaches the terrain, limiting the search to `horizon`.
fn ground_hit(ray: vec3f) -> f32 {
    // Begin at the upper height bound. The steepest possible slope limits each step
    // towards the ground.
    var depth = max((view.eye.y - highest_ground) / max(-ray.y, 1e-6), 0.0);
    let closing = -ray.y + steepest * length(ray.xz);
    if closing <= 0.0 {
        return horizon;
    }
    for (var i = 0u; i < 40u && depth < horizon; i++) {
        let point = view.eye + depth * ray;
        let above = point.y - ground_at(point.xz).x;
        depth += above / closing;
        if above < 0.0005 * depth {
            break;
        }
    }
    return min(depth, horizon);
}

struct WalkerHit {
    depth: f32,
    // Estimated share of this pixel covered by the walker.
    covered: f32,
}

// Estimate the depth and coverage of the walker, including pixels that just graze it.
fn walker_hit(ray: vec3f, pixel: f32) -> WalkerHit {
    let low = view.feet + vec3f(0.0, view.walker_radius, 0.0);
    let high = view.feet + vec3f(0.0, view.walker_height - view.walker_radius, 0.0);
    let nearest = segment_closest_parameters_3d(view.eye, view.eye + horizon * ray, low, high);
    var depth = nearest.x * horizon;
    let gap = distance(view.eye + depth * ray, mix(low, high, nearest.y)) - view.walker_radius;
    let covered = saturate(0.5 - gap / (pixel * max(depth, 0.01)));
    if covered <= 0.0 {
        return WalkerHit(horizon, 0.0);
    }

    // For rays inside the outline, start in front of the walker and advance to its
    // surface.
    if gap < 0.0 {
        depth = max(depth - 2.0 * view.walker_height, 0.0);
        for (var i = 0u; i < 32u; i++) {
            let away = walker_grad(view.eye + depth * ray, view.feet, view.walker_height, view.walker_radius).x;
            depth += away / length(ray);
            if away < 0.001 {
                break;
            }
        }
    }
    return WalkerHit(depth, covered);
}

// Add windblown curls to the sampled density to show detail finer than the simulation
// grid.
fn curly_density(point: vec3f) -> f32 {
    let tile = (point - vec3f(view.drift.x, 0.0, view.drift.y)) / curl_width;
    let curl = view.detail * textureSampleLevel(curls, repeating_sampler, tile, 0.0).xyz;
    let density = density_at(view, mist, smooth_sampler, point + view.spacing * curl);
    return density * max(1.0 + 0.4 * curl.y, 0.0);
}

// Estimate the fraction of sunlight reaching `point`. Beyond the simulated region,
// approximate the mist as a uniform layer.
fn sun_through_mist(point: vec3f) -> f32 {
    let uv = grid_uv(view, mist, point);
    let share = grid_share(mist, uv);
    var even = 0.0;
    if share < 1.0 {
        // Estimate the amount of mist above this point from the layer's bell-shaped
        // density curve.
        let x = max(point.y - ground_at(point.xz).x, 0.0) / view.layer.depth;
        let above = 0.886 * view.layer.depth * exp(-1.1 * x - 0.8 * x * x);
        even = beer_lambert(view.thickness * view.layer.density * above / sun.y).transmittance;
    }
    return mix(even, textureSampleLevel(light, smooth_sampler, uv, 0.0).x, share);
}

// Return the fraction of direct sun left after the walker's shadow, from 0 in full
// shadow to 1 in full sun.
fn walker_shadow(point: vec3f) -> f32 {
    let far = 12.0;
    let low = view.feet + vec3f(0.0, view.walker_radius, 0.0);
    let high = view.feet + vec3f(0.0, view.walker_height - view.walker_radius, 0.0);
    if view.walker_radius <= 0.0 || dot(high - point, sun) < -1.0 || distance(low, point) > far {
        return 1.0;
    }
    let nearest = segment_closest_parameters_3d(point, point + far * sun, low, high);
    let gap = distance(point + nearest.x * far * sun, mix(low, high, nearest.y)) - view.walker_radius;
    let softness = 0.02 + 0.02 * nearest.x * far;
    return smoothstep(-softness, softness, gap);
}

// Accumulate light from the mist up to `stop` in RGB. Alpha records how much background
// light gets through.
fn collect(ray: vec3f, stop: f32, pixel: vec2u) -> vec4f {
    // Skip the part of the ray above the mist.
    let top = highest_ground + 2.4 * view.layer.depth;
    var near = 0.0;
    var far = stop;
    if view.eye.y > top {
        near = (view.eye.y - top) / max(-ray.y, 1e-6);
    } else if ray.y > 0.0 {
        far = min(far, (top - view.eye.y) / ray.y);
    }
    if near >= far {
        return vec4f(0.0, 0.0, 0.0, 1.0);
    }

    // Mist glows when viewed towards the sun because droplets scatter light mostly
    // forwards.
    let ray_length = length(ray);
    let glow = pi * henyey_greenstein(dot(ray, sun) / ray_length, 0.65);
    let start = bayer_threshold(pixel, 4u);

    var colour = vec3f(0.0);
    var clear = 1.0;
    var depth = near;
    for (var i = 0u; i < march_steps && depth < far && clear > 0.005; i++) {
        // Sample about once per cell near the camera and spread samples farther apart
        // with distance.
        let stride = min(max(view.spacing / ray_length, 0.035 * depth), far - depth);
        let point = view.eye + (depth + start * stride) * ray;
        depth += stride;
        let density = curly_density(point);
        if density < 0.002 {
            continue;
        }

        let weights = beer_lambert(view.thickness * density * stride * ray_length);
        let sunny = walker_shadow(point) * sun_through_mist(point);
        colour += clear * weights.opacity * (glow * sunny * sunlight + 0.8 * skylight);
        clear *= weights.transmittance;
    }
    return vec4f(colour, clear);
}

// Trace one ray per 2 × 2 block of pixels up to the ground, walker or horizon.
@fragment
fn march(@builtin(position) position: vec4f) -> Mist {
    let ray = view_ray(position.xy / half_size());
    let walker = walker_hit(ray, 2.0 * view.pixel);
    let stop = min(ground_hit(ray), select(horizon, walker.depth, walker.covered > 0.5));
    return Mist(collect(ray, stop, vec2u(position.xy)), stop);
}

// Draw the surfaces and the mist in front of them at full resolution.
@fragment
fn paint(@builtin(position) position: vec4f) -> @location(0) vec4f {
    let ray = view_ray(position.xy / (2.0 * half_size()));
    let walker = walker_hit(ray, view.pixel);
    let ground = ground_hit(ray);

    // At the outline, split the pixel between rays that hit the walker and rays that
    // pass by.
    var colour = vec3f(0.0);
    if walker.covered < 1.0 {
        colour = through_mist(background(ray, ground), ray, ground, position.xy);
    }
    if walker.covered > 0.0 {
        let point = view.eye + walker.depth * ray;
        colour = mix(colour, through_mist(walker_colour(point), ray, walker.depth, position.xy), walker.covered);
    }
    return vec4f(tone_map_aces_narkowicz_vec3f(colour), 1.0);
}

// Show `behind` through the mist. Trace a new ray if nearby samples end at different
// depths.
fn through_mist(behind: vec3f, ray: vec3f, stop: f32, pixel: vec2f) -> vec3f {
    let enlarged = enlarge(mist_colour, mist_stop, pixel, stop);
    var between = enlarged.colour;
    if !enlarged.is_matched {
        between = collect(ray, stop, vec2u(pixel));
    }
    return between.rgb + between.a * behind;
}

// Return the sky colour with a brighter horizon and a halo around the sun.
fn sky(ray: vec3f) -> vec3f {
    let direction = normalize(ray);
    let low = pow(1.0 - saturate(direction.y), 5.0);
    let towards_sun = max(dot(direction, sun), 0.0);
    let glow = 0.18 * pow(towards_sun, 6.0) + 0.5 * pow(towards_sun, 90.0) + 12.0 * smoothstep(0.99985, 0.99993, towards_sun);
    return mix(vec3f(0.05, 0.09, 0.17), vec3f(0.20, 0.19, 0.19), low) + glow * sunlight;
}

// Show the sky beyond the viewing limit and shade the ground up to it.
fn background(ray: vec3f, hit: f32) -> vec3f {
    if hit >= horizon {
        return sky(ray);
    }
    let point = view.eye + hit * ray;
    let land = ground_at(point.xz);
    let normal = normalize(vec3f(-land.y, 1.0, -land.z));

    // Fade fine variations in grass colour as the ground recedes.
    let fine = 1.0 - smoothstep(10.0, 40.0, hit);
    let mottle = gradient_noise_2d(0.7 * point.xz, 1u) + fine * 0.8 * gradient_noise_2d(6.0 * point.xz, 2u);
    let grass = vec3f(0.075, 0.095, 0.04) * (1.0 + 0.6 * mottle);
    let sunny = max(dot(normal, sun), 0.0) * walker_shadow(point) * sun_through_mist(point);
    let to_walker = distance(point.xz, view.feet.xz) / max(view.walker_radius, 0.01);
    let open_sky = 1.0 - 0.6 * exp(-0.5 * to_walker * to_walker);
    var colour = grass * (sunny * sunlight + open_sky * skylight);

    // Mark the inner grid boundary on the ground. Fade the line from 2 to 5 cm on either
    // side.
    if view.outline > 0.0 {
        let cell = point.xz / view.spacing - vec2f(view.corner.xz);
        let sides = min(cell - 1.0, vec2f(textureDimensions(mist).xz) - 2.0 - cell);
        let gap = abs(min(sides.x, sides.y)) * view.spacing;
        colour = mix(colour, vec3f(0.9, 0.35, 0.05), 1.0 - smoothstep(0.02, 0.05, gap));
    }
    let haze = sky(vec3f(ray.x, 0.0, ray.z));
    return mix(haze, colour, exp(-pow(hit * length(ray) / 60.0, 2.0)));
}

// Combine sunlight on the walker with light from the sky above and the ground below.
fn walker_colour(point: vec3f) -> vec3f {
    let normal = normalize(walker_grad(point, view.feet, view.walker_height, view.walker_radius).yzw);
    let sunny = max(dot(normal, sun), 0.0) * sun_through_mist(point);
    let around = mix(vec3f(0.05, 0.05, 0.04), skylight, 0.5 + 0.5 * normal.y);
    return vec3f(0.55, 0.12, 0.05) * (sunny * sunlight + around);
}

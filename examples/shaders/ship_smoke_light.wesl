//! Light the smoke with sunlight, skylight and cannon flashes. Run `light_smoke` once per frame
//! after the last smoke step and the shadow map pass. Use half the smoke grid's cell count
//! along each axis.

import nibe_gpu::geom::box::box_ray_interval_3d;
import nibe_gpu::light::medium::beer_lambert;
import package::ship_look::{daylight, skylight, sun_direction, sun_reaches};
import package::ship_smoke::{SmokeWindow, blast_time, smoke_thickness, window_box, window_uv};
import package::smoke_scene::smoke_density;

@group(0) @binding(10) var smooth_sampler: sampler;
@group(0) @binding(11) var gas: texture_3d<f32>;
@group(0) @binding(12) var light_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(20) var<storage, read> window: SmokeWindow;

// Sample counts towards the sun and straight up, followed by the maximum distance in metres.
const sun_steps = 14u;
const sky_steps = 6u;
const sun_way = 34.0;

// Fraction of red, green and blue light scattered by the smoke.
const white = vec3f(0.86, 0.85, 0.83);

// Flash colour and strength before fading with time and distance.
const flash = vec3f(30.0, 17.0, 6.0);

// Estimate optical depth from `point` along `direction`. Thicker smoke blocks more light.
fn depth_towards(point: vec3f, direction: vec3f, steps: u32) -> f32 {
    let span = box_ray_interval_3d(window_box(&window), point, direction, 0.0, sun_way);
    let stride = max(span.y - span.x, 0.0) / f32(steps);
    var sum = 0.0;
    for (var i = 0u; i < steps; i++) {
        // Sample more often nearby to capture detail at the edge of the cloud.
        let share = (f32(i) + 0.5) / f32(steps);
        let place = point + (span.x + share * share * f32(steps) * stride) * direction;
        sum += 2.0 * share * smoke_density(gas, smooth_sampler, window_uv(&window, place));
    }
    return smoke_thickness * sum * stride;
}

@compute @workgroup_size(4, 4, 4)
fn light_smoke(@builtin(global_invocation_id) texel: vec3u) {
    let uv = (vec3f(texel) + 0.5) / vec3f(textureDimensions(light_out));
    let box = window_box(&window);
    let point = mix(box.low, box.high, uv);

    // Light scattered several times reaches deeper into the cloud. Let 35% of the sunlight
    // fade more slowly to approximate this effect.
    let sun_depth = depth_towards(point, sun_direction, sun_steps);
    let from_sun = 0.65 * beer_lambert(sun_depth).transmittance + 0.35 * beer_lambert(0.2 * sun_depth).transmittance;
    var light = 0.8 * from_sun * sun_reaches(point, vec3f(0.0)) * daylight();
    let sky_depth = depth_towards(point, vec3f(0.0, 1.0, 0.0), sky_steps);
    light += 0.8 * beer_lambert(0.3 * sky_depth).transmittance * skylight();

    // Each flash lights nearby smoke most strongly just after the shot.
    for (var i = 0u; i < window.blast_count; i++) {
        let blast = window.blasts[i];
        let offset = blast.muzzle + 2.0 * blast.direction - point;
        light += (1.0 - blast.since / blast_time) * flash / (4.0 + dot(offset, offset));
    }
    textureStore(light_out, texel, vec4f(white * light, 1.0));
}

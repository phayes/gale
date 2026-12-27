//! Estimate how much sunlight and skylight reach each part of the smoke. Run
//! `light_smoke` once per frame after the final simulation step, with one invocation per
//! lighting texel.

import nibe_gpu::light::medium::beer_lambert;
import package::smoke_scene::{SmokeView, ball_shadow, grid_span, grid_uv, smoke_density, sun};

@group(0) @binding(0) var<uniform> view: SmokeView;
@group(0) @binding(1) var smooth_sampler: sampler;
// Read smoke density from red. Lighting ignores the temperature in green.
@group(0) @binding(2) var gas: texture_3d<f32>;
// Red and green store the fractions of sunlight and skylight that reach each point.
@group(0) @binding(3) var light_out: texture_storage_3d<rgba16float, write>;

// Trace more samples towards the sun than straight up to keep shadows sharp.
const sun_steps = 24u;
const sky_steps = 8u;

// Estimate optical depth along a unit direction from `start` to the box edge.
// Greater depth means less light gets through. A ray that misses contributes zero.
fn smoke_ahead(start: vec3f, direction: vec3f, steps: u32) -> f32 {
    let span = grid_span(view, gas, start, direction, 100.0);
    if span.x >= span.y {
        return 0.0;
    }
    let stride = (span.y - span.x) / f32(steps);
    var sum = 0.0;
    for (var i = 0u; i < steps; i++) {
        let point = start + (span.x + (f32(i) + 0.5) * stride) * direction;
        sum += smoke_density(gas, smooth_sampler, grid_uv(view, gas, point));
    }
    return view.thickness * sum * stride;
}

// Estimate the sunlight and light from the sky at each point in the lighting grid.
@compute @workgroup_size(4, 4, 4)
fn light_smoke(@builtin(global_invocation_id) texel: vec3u) {
    let size = view.spacing * vec3f(textureDimensions(gas));
    let point = view.origin + size * (vec3f(texel) + 0.5) / vec3f(textureDimensions(light_out));

    // Let some light penetrate deeper to approximate light scattered through the smoke.
    // Scattered light arrives from all around, so it also reaches into the ball's shadow.
    let depth = smoke_ahead(point, sun, sun_steps);
    let direct = beer_lambert(depth).transmittance * ball_shadow(view, point);
    let scattered = beer_lambert(0.15 * depth).transmittance;
    let sunlight = 0.75 * direct + 0.25 * scattered;
    let skylight = beer_lambert(0.35 * smoke_ahead(point, vec3f(0.0, 1.0, 0.0), sky_steps)).transmittance;
    textureStore(light_out, texel, vec4f(sunlight, skylight, 0.0, 0.0));
}

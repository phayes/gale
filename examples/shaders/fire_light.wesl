//! Estimate how much firelight and skylight reach the smoke. After the last simulation
//! step of each frame, run `gather` once and then `light_fire` and `light_ground` once.
//!
//! Use `lamp_counts` for the number of `gather` workgroups along each axis. Run one
//! invocation of `light_fire` and `light_ground` per texel in the textures they write.

import nibe_gpu::light::medium::beer_lambert;
import package::fire_scene::{Lamp, glow, ground_place, lamp_counts, lamp_light, lamp_total};
import package::smoke_scene::{SmokeView, grid_span, grid_uv, smoke_density};

@group(0) @binding(0) var<uniform> view: SmokeView;
@group(0) @binding(1) var smooth_sampler: sampler;
// Red gives smoke density. Green gives the temperature above the surrounding air in
// kelvin.
@group(0) @binding(2) var gas: texture_3d<f32>;
// RGB adds up firelight from all directions. Alpha gives the fraction of skylight that
// gets through the smoke.
@group(0) @binding(3) var light_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(4) var<storage, read_write> lamps_out: array<Lamp, lamp_total>;
@group(0) @binding(5) var<storage, read> lamps: array<Lamp, lamp_total>;
// Firelight on the ground in RGB. Use `ground_uv` to map ground positions to texture coordinates.
@group(0) @binding(6) var ground_out: texture_storage_2d<rgba16float, write>;

// Number of samples along each axis of a block of gas.
const samples = 8u;
const sky_steps = 8u;

// Combine the glow from one block into a lamp. Place it closer to the brighter samples.
@compute @workgroup_size(1)
fn gather(@builtin(global_invocation_id) block: vec3u) {
    let size = view.spacing * vec3f(textureDimensions(gas)) / vec3f(lamp_counts);
    let low = view.origin + size * vec3f(block);

    var light = vec3f(0.0);
    var middle = vec3f(0.0);
    var total = 0.0;
    var thickness = 0.0;
    for (var i = 0u; i < samples * samples * samples; i++) {
        let index = vec3u(i, i / samples, i / (samples * samples)) % samples;
        let point = low + size * (vec3f(index) + 0.5) / f32(samples);
        let uv = grid_uv(view, gas, point);
        let blocking = view.thickness * smoke_density(gas, smooth_sampler, uv);
        let given = blocking * glow(textureSampleLevel(gas, smooth_sampler, uv, 0.0).y);
        let strength = given.x + given.y + given.z;
        light += given;
        middle += strength * point;
        total += strength;
        thickness += blocking;
    }

    // Estimate how much light escapes the smoke in this block. In thin smoke, use the
    // first two terms of the series to avoid losing precision when dividing two tiny
    // values.
    let count = f32(samples * samples * samples);
    let depth = size.x * thickness / count;
    let escaping = select(beer_lambert(depth).opacity / max(depth, 1e-3), 1.0 - 0.5 * depth, depth < 1e-3);

    let volume = size.x * size.y * size.z;
    let position = select(low + 0.5 * size, middle / max(total, 1e-9), total > 1e-9);
    lamps_out[block.x + lamp_counts.x * (block.y + lamp_counts.y * block.z)] =
        Lamp(position, 0.5 * size.x, light * (escaping * volume / count));
}

// Add up the light that all the lamps cast on the ground.
@compute @workgroup_size(8, 8)
fn light_ground(@builtin(global_invocation_id) texel: vec3u) {
    let place = ground_place((vec2f(texel.xy) + 0.5) / vec2f(textureDimensions(ground_out)));
    var sum = vec3f(0.0);
    for (var i = 0u; i < lamp_total; i++) {
        sum += lamp_light(lamps[i], vec3f(place.x, 0.0, place.y), vec3f(0.0, 1.0, 0.0));
    }
    textureStore(ground_out, texel.xy, vec4f(sum, 0.0));
}

// Add the light from all the lamps and estimate the skylight at this point in the grid.
@compute @workgroup_size(4, 4, 4)
fn light_fire(@builtin(global_invocation_id) texel: vec3u) {
    let size = view.spacing * vec3f(textureDimensions(gas));
    let point = view.origin + size * (vec3f(texel) + 0.5) / vec3f(textureDimensions(light_out));

    var firelight = vec3f(0.0);
    for (var i = 0u; i < lamp_total; i++) {
        let offset = lamps[i].position - point;
        firelight += lamps[i].light / (dot(offset, offset) + lamps[i].reach * lamps[i].reach);
    }

    // Sample the smoke directly overhead to see how much skylight it blocks.
    let up = vec3f(0.0, 1.0, 0.0);
    let span = grid_span(view, gas, point, up, 100.0);
    let stride = max(span.y - span.x, 0.0) / f32(sky_steps);
    var sum = 0.0;
    for (var i = 0u; i < sky_steps; i++) {
        let place = point + (span.x + (f32(i) + 0.5) * stride) * up;
        sum += smoke_density(gas, smooth_sampler, grid_uv(view, gas, place));
    }
    let skylight = beer_lambert(0.35 * view.thickness * sum * stride).transmittance;
    textureStore(light_out, texel, vec4f(firelight, skylight));
}

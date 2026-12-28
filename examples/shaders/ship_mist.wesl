//! Sea mist gathers around the ship as the wind dies down. Thick patches called banks
//! drift across the water. A thinner layer, the veil, softens the outline of the masts
//! and obscures the horizon.
//!
//! Use `amount` from 0 for clear air to 1 for the thickest mist. Optical depth measures
//! how much light the mist blocks. At depth 0 all light passes through. At depth 1
//! about 37% gets through.

import gale_gpu::effects::mist::{MistLayer, mist_density};
import package::ocean_sky::clear_sky;

// At full strength, each metre at sea level adds this much optical depth in an even
// bank or in the veil.
const bank_thickness = 0.03;
const veil_thickness = 0.0025;

// At this height in metres, the veil is about 37% as dense as it is at sea level.
const veil_height = 28.0;

/// Maximum depth in metres along the camera's forward axis for drawing sea mist.
public const mist_reach = 3000.0;

/// Returns the settings for low banks of mist. As `amount` rises from 0 to 1,
/// the banks grow denser and reach higher above the water.
@must_use
public fn mist_banks(amount: f32) -> MistLayer {
    return MistLayer(amount, 3.0 + 5.0 * amount, 0.75, 75.0, 0.0);
}

/// Returns the optical depth per metre in a bank at `height` metres above sea level.
/// Give `place` as the x and z coordinates in metres and `drift` as the distance
/// the banks have moved along those axes in metres.
@must_use
public fn bank_depth(place: vec2f, height: f32, drift: vec2f, amount: f32) -> f32 {
    return bank_thickness * mist_density(place, height, drift, mist_banks(amount));
}

/// Returns where the line of sight enters and leaves the banks between 0 and `stop`.
/// Start `height` metres above the sea. For each unit along the line, `rise` gives
/// the change in height in metres. A negative value means looking down.
/// If the first distance equals or exceeds the second, the line misses the banks.
@must_use
public fn bank_span(height: f32, rise: f32, stop: f32, amount: f32) -> vec2f {
    // Stop counting mist where its density falls to about 0.3% of the density at sea level.
    let above = height - 2.4 * mist_banks(amount).depth;
    if above > 0.0 {
        return vec2f(select(stop, min(above / -rise, stop), rise < 0.0), stop);
    }
    return vec2f(0.0, select(stop, min(above / -rise, stop), rise > 0.0));
}

/// Returns the total optical depth of the veil over `way` metres of the line of sight.
/// Start `height` metres above sea level. Set `climb` to the change in height per metre,
/// negative when looking down.
@must_use
public fn veil_depth(height: f32, climb: f32, way: f32, amount: f32) -> f32 {
    let lost = climb * way / veil_height;
    let share = select((1.0 - exp(-lost)) / lost, 1.0 - 0.5 * lost, abs(lost) < 1e-3);
    return amount * veil_thickness * exp(-height / veil_height) * way * share;
}

/// Returns the colour of dense mist in linear RGB for the viewing direction `ray`.
/// Set `sunny` to the fraction of sunlight reaching the mist, from 0 in full shadow
/// to 1 in full sun.
@must_use
public fn mist_light(ray: vec3f, sunny: f32) -> vec3f {
    let level = normalize(vec3f(ray.x, 1e-6, ray.z));
    return clear_sky(level, 0.0) * (0.55 + 0.4 * sunny);
}

/// Estimates how mist changes the appearance of soft objects such as cannon smoke.
/// Treats the banks as evenly spread across the water. The path runs from `eye` to
/// `eye + distance * ray` in metres. RGB gives the light added by the mist. Alpha
/// gives the fraction of light from the object that reaches the camera.
@must_use
public fn even_mist(eye: vec3f, ray: vec3f, distance: f32, amount: f32) -> vec4f {
    let ray_length = length(ray);
    var depth = veil_depth(eye.y, ray.y / ray_length, distance * ray_length, amount);
    let span = bank_span(eye.y, ray.y, distance, amount);
    let stride = max(span.y - span.x, 0.0) / 8.0;
    var layer = mist_banks(amount);
    layer.patchiness = 0.0;
    for (var i = 0.0; i < 8.0; i += 1.0) {
        let height = eye.y + (span.x + (i + 0.5) * stride) * ray.y;
        depth += bank_thickness * mist_density(vec2f(0.0), height, vec2f(0.0), layer) * stride * ray_length;
    }
    let clear = exp(-depth);
    return vec4f((1.0 - clear) * mist_light(ray, 1.0), clear);
}

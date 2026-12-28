//! Models the sea mist that gathers around the ship in calm weather.
//! The hull leaves a wake in the mist. When the cannons fire, expanding gas pushes
//! the mist aside. Heat travels with the air and widens the gap after the shots.
//!
//! When drawing the mist, multiply its density by the scene's `mist` value.

import gale_gpu::effects::mist::{MistLayer, mist_density};
import gale_gpu::solvers::gas::GasMaterial;
import package::ocean_sky::clear_sky;
import package::ship_smoke::SmokeWindow;

/// Settings for one simulation step, supplied by `demo/ship_mist.js`.
public struct MistSettings {
    /// Air velocity along x and z in m/s, including the slow drift in calm weather.
    wind: vec2f,
    /// Seconds since the last order to fire on each side, measured at the end of the step.
    /// Give the left side (port) first and the right side (starboard) second.
    firing_ages: vec2f,
    /// Total displacement of the drifting patches along x and z in metres.
    drift: vec2f,
    /// Length of the step in seconds.
    dt: f32,
    /// Elapsed time in the mist simulation, in seconds.
    time: f32,
    /// Set to 1 to start with undisturbed mist or 0 to keep the existing wake.
    is_fresh: u32,
}

/// Mist forms patches about 40 m across. At 2.4 m above the sea, about 37% of the
/// surface density remains. A cleared patch recovers about 60% of its density in a minute.
public const layer = MistLayer(1.0, 2.4, 0.5, 40.0, 0.015);

/// Controls how quickly mist settles back into the wake, how strongly the air swirls
/// and how quickly hot air rises and cools after a shot.
public const mist_material = GasMaterial(285.0, 0.2, 0.03, 2.0, 0.0, 0.0, 0.15);

/// Maximum rate at which a cannon blast adds gas to a grid cell, in cell volumes per second.
/// A higher rate pushes the mist farther from the ship.
public const blast_swell = 500.0;

/// Temperature rise in kelvin above the surrounding air at full blast strength.
public const blast_heating = 1900.0;

/// Rate at which heat thins the mist, per second for each kelvin above the surrounding
/// air temperature. Warmer air clears mist faster.
public const drying = 0.1;

/// Grid size in cells along x, y and z. Keep in sync with `CELLS` in `demo/ship_mist.js`.
public const mist_cells = vec3u(160, 8, 160);
/// Side length of a cell in metres. Keep in sync with `SPACING` in `demo/ship_mist.js`.
public const mist_spacing = 1.0;

/// Controls how much light the mist blocks. At density 1, each metre lets about 64% through.
public const mist_thickness = 0.45;

/// Height in metres where drawing stops. Only about 0.3% of the surface density remains.
public const mist_top = 2.4 * 2.4;

/// Maximum depth in metres along the camera axis at which mist is visible.
public const mist_reach = 4000.0;

// Start the grid below sea level so the sea blocks air moving down through the surface.
const lowest = -1.5 * mist_spacing;

// Offset the grid centre this many metres behind the ship to leave room for the wake.
const astern = 36.0;

/// Returns the grid corner with the lowest x, y and z coordinates, in metres.
/// Pass the ship's centre in metres and a horizontal unit vector pointing towards the bow.
/// The grid follows the ship in whole cells so the wake stays in place as the ship moves.
@must_use
public fn mist_corner(ship: vec3f, bow: vec2f) -> vec3f {
    let middle = round((ship.xz - astern * bow) / mist_spacing);
    let corner = mist_spacing * (middle - 0.5 * vec2f(mist_cells.xz));
    return vec3f(corner.x, lowest, corner.y);
}

/// Returns the density before the ship or guns disturb the mist. Give the scene position
/// and the accumulated drift along x and z in metres.
@must_use
public fn calm_density(point: vec3f, drift: vec2f) -> f32 {
    return mist_density(point.xz, point.y, drift, layer);
}

/// Returns the mist density at `point` in the scene. Near the grid edges, the wake fades
/// smoothly into the undisturbed mist beyond the ship.
///
/// Pass the current grid placement in `window` and its density texture in `gas`.
/// Use a linear sampler clamped at the edges. Give `point` and horizontal `drift` in metres.
@must_use
public fn density_at(
    window: ptr<storage, SmokeWindow>,
    gas: texture_3d<f32>,
    smooth_sampler: sampler,
    point: vec3f,
    drift: vec2f,
) -> f32 {
    let dims = vec3f(mist_cells);
    let cell = (point - window.origin) / mist_spacing;
    let sides = min(cell.xz - 1.0, dims.xz - 2.0 - cell.xz);
    let share = smoothstep(0.0, 10.0, min(sides.x, sides.y)) * smoothstep(0.0, 1.5, dims.y - 2.0 - cell.y);
    var density = 0.0;
    if share < 1.0 {
        density = (1.0 - share) * calm_density(point, drift);
    }
    if share > 0.0 {
        density += share * textureSampleLevel(gas, smooth_sampler, cell / dims, 0.0).x;
    }
    return density;
}

/// Returns the start and end of the visible mist along a viewing ray, limited to
/// the interval from 0 to `stop`. If the start equals or exceeds the end, no mist is visible.
///
/// Give the camera's height above the sea in metres and the vertical change in metres
/// per ray unit as `rise`. Measure `stop` and the result in the same ray units.
@must_use
public fn mist_span(height: f32, rise: f32, stop: f32) -> vec2f {
    let above = height - mist_top;
    let crossing = min(abs(above) / max(abs(rise), 1e-9), stop);
    if above > 0.0 {
        return vec2f(select(stop, crossing, rise < 0.0), stop);
    }
    return vec2f(0.0, select(stop, crossing, rise > 0.0));
}

/// Returns the mist colour in linear RGB for the viewing direction `ray`.
/// Set `sunny` to the fraction of sunlight reaching the mist, from 0 in shade to 1 in full sun.
@must_use
public fn mist_light(ray: vec3f, sunny: f32) -> vec3f {
    let level = normalize(vec3f(ray.x, 1e-6, ray.z));
    return clear_sky(level, 0.0) * (0.5 + 0.5 * sunny);
}

/// Estimates how mist affects the view of a soft feature such as cannon smoke.
/// It ignores patches and the wake. RGB gives the light the mist adds, and alpha gives
/// the fraction of background light that reaches the camera.
///
/// Start at `eye` in metres and look towards `eye + distance * ray`.
/// Set `amount` from 0 for clear air to 1 for full mist.
@must_use
public fn even_mist(eye: vec3f, ray: vec3f, distance: f32, amount: f32) -> vec4f {
    let span = mist_span(eye.y, ray.y, distance);
    let stride = max(span.y - span.x, 0.0) / 8.0;
    var even = layer;
    even.patchiness = 0.0;
    var total = 0.0;
    for (var i = 0.0; i < 8.0; i += 1.0) {
        let height = eye.y + (span.x + (i + 0.5) * stride) * ray.y;
        total += mist_density(vec2f(0.0), height, vec2f(0.0), even);
    }
    let clear = exp(-amount * mist_thickness * total * stride * length(ray));
    return vec4f((1.0 - clear) * mist_light(ray, 1.0), clear);
}

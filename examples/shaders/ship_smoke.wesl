//! Simulate, light and draw cannon smoke on a shared grid that moves with the wind.
//!
//! Positions are in scene coordinates in metres. The grid stores air velocity relative to
//! the wind, so zero means the air travels with the wind.

import gale_gpu::collision::surface::rigid_point_velocity_3d;
import gale_gpu::dynamics::rigid_body::{RigidState_3d, rigid_point_position_3d};
import gale_gpu::effects::fire::{FireMaterial, FireStep, fire_step};
import gale_gpu::solvers::gas::{GasMaterial, gas_fade};
import nibe_gpu::geom::box::Box_3d_f32;
import nibe_gpu::noise::gradient::gradient_noise_3d;
import nibe_gpu::transforms::quaternion::quat_rotate;
import package::ship_guns::{PartCopy, first_barrel, gun_count, gun_direction, gun_muzzle, gun_since_fired};

/// Inputs that `demo/ship_smoke.js` supplies for each smoke step.
public struct SmokeSettings {
    /// Wind along the scene's x and z axes in m/s, in that order.
    wind: vec2f,
    /// Seconds since each side's last order to fire at the end of the step, left (port)
    /// first and right (starboard) second.
    firing_ages: vec2f,
    /// Duration of this step in seconds.
    dt: f32,
    /// Seconds of smoke simulation so far. This changes the shape of the jets over time.
    time: f32,
    /// Set to 1 to clear the smoke and reposition the grid around the ship before stepping.
    /// Use 0 to continue from the previous step.
    is_fresh: u32,
}

/// A jet of burning gas from one cannon. `muzzle` gives its starting point in scene coordinates.
public struct Blast {
    muzzle: vec3f,
    /// Time since this shot in seconds.
    since: f32,
    /// Unit vector along the barrel in scene coordinates.
    direction: vec3f,
    /// Zero-based index of the firing gun.
    gun: u32,
    /// Gas velocity in the scene in m/s, including the muzzle's motion.
    velocity: vec3f,
}

/// Maximum number of jets the grid can receive in one step.
public const most_blasts = 16u;

/// Grid position and active jets. Run `place_smoke` before each step to update them.
/// Read the first `blast_count` entries of `blasts`.
public struct SmokeWindow {
    /// Grid corner with the lowest x, y and z, in metres.
    origin: vec3f,
    blast_count: u32,
    /// Extra movement beyond wind drift, in whole cells along x, y and z.
    shift: vec3i,
    /// Total wind drift in metres. This keeps the fine curls moving with the smoke
    /// when the grid shifts back towards the ship.
    carried: vec3f,
    blasts: array<Blast, most_blasts>,
}

/// Cell counts along x, y and z. Match `CELLS` in `demo/ship_smoke.js`.
public const smoke_cells = vec3u(160, 40, 160);
/// Width of each cubic cell in metres. Match `SPACING` in `demo/ship_smoke.js`.
public const smoke_spacing = 0.8;

/// Surrounding air temperature in kelvin.
public const smoke_ambient = 285.0;

/// Controls how cannon smoke rises, swirls, thins and cools. A small
/// constant loss of density clears the last wisps.
public const smoke_material = GasMaterial(smoke_ambient, 9.8, 0.0, 1.8, 0.08, 0.003, 5.0);

/// The drawing pass skips samples below this density. `is_smoky` uses
/// the same cutoff when checking each cell for smoke.
public const least_smoke = 0.001;
// Keep simulating while any cell is at least this many kelvin above ambient.
// Warm air can still lift smoke.
const least_heating = 1.0;

/// Optical depth per metre at density 1. Higher values let less light through.
public const smoke_thickness = 1.1;

/// Duration of the jet from each muzzle in seconds.
public const blast_time = 0.2;

// Half the grid dimensions in metres. The grid starts below sea level to include the water surface.
const half_size = 0.5 * smoke_spacing * vec3f(smoke_cells);
const lowest = -1.5 * smoke_spacing;

// Maximum downwind offset of the grid centre in metres. This leaves room for drifting smoke.
const lead = 22.0;

// Minimum horizontal clearance in metres from the ship's centre to each edge during firing.
const room = 34.0;

// Burning powder forms a short jet ahead of the muzzle. Distances are in metres, speed in m/s
// and heating in kelvin above the surrounding air.
const powder = FireMaterial(700.0, 14.0, 1500.0, 2.6, 2.5);
const blast_start = 0.7;
const blast_length = 3.4;
const blast_radius = 1.05;
const blast_speed = 60.0;
const blast_heating = 1900.0;
const blast_smoke = 1.1;
const blast_fuel = 1.0;

/// Returns the grid's low corner in metres for a ship centred at `ship`. The grid extends
/// farther downwind. Pass the wind velocity relative to the ship along x and z in m/s as `drift`.
@must_use
public fn smoke_corner(ship: vec3f, drift: vec2f) -> vec3f {
    let ahead = lead * drift / max(length(drift), 4.0);
    return vec3f(ship.xz + ahead - half_size.xz, lowest).xzy;
}

/// Returns true if the ship's centre is less than 34 m from a side of the grid or outside it.
/// Pass the ship's centre and the grid's low corner in metres. Only x and z matter.
@must_use
public fn is_ship_near_edge(ship: vec3f, corner: vec3f) -> bool {
    let offset = ship.xz - corner.xz - half_size.xz;
    return any(abs(offset) > half_size.xz - room);
}

/// Returns the muzzle position, firing direction and gas velocity in scene coordinates,
/// including the ship's motion. Pass the gun index, its barrel, the hull state and the seconds
/// since firing. The gas leaves the muzzle at 60 m/s.
@must_use
public fn gun_blast(gun: u32, barrel: PartCopy, hull: RigidState_3d, since: f32) -> Blast {
    let muzzle = rigid_point_position_3d(hull.pose, gun_muzzle(barrel));
    let direction = quat_rotate(hull.pose.orientation, gun_direction(barrel));
    let moving = rigid_point_velocity_3d(hull.velocity, hull.spin, muzzle - hull.pose.position);
    return Blast(muzzle, since, direction, gun, moving + blast_speed * direction);
}

/// Records up to `most_blasts` active cannon blasts in `window.blasts` and sets
/// `window.blast_count` to the number recorded. Pass the ship's part copies and hull state.
/// Give `firing_ages` in seconds since each side's last order to fire at the end of the step,
/// left (port) first and right (starboard) second.
public fn list_blasts(
    window: ptr<storage, SmokeWindow, read_write>,
    copies: ptr<storage, array<PartCopy>>,
    hull: RigidState_3d,
    firing_ages: vec2f,
) {
    var count = 0u;
    for (var i = 0u; i < gun_count && count < most_blasts; i++) {
        let barrel = copies[first_barrel + i];
        let since = gun_since_fired(i, barrel, firing_ages);
        if since >= 0.0 && since < blast_time {
            window.blasts[count] = gun_blast(i, barrel, hull, since);
            count++;
        }
    }
    window.blast_count = count;
}

/// Returns the fraction of air the jet replaces at `point`, from 0 to 1. Pass a blast that
/// has started and the simulation time in seconds. The fraction falls to zero by `blast_time`.
@must_use
public fn blast_share(blast: Blast, point: vec3f, time: f32) -> f32 {
    let offset = point - blast.muzzle;
    let along = clamp(dot(offset, blast.direction), blast_start, blast_start + blast_length);
    let away = distance(offset, along * blast.direction);
    if away > 2.0 * blast_radius + smoke_spacing {
        return 0.0;
    }

    // Vary the jet's radius to give the smoke an uneven outline.
    let lumps = gradient_noise_3d(1.4 * offset - vec3f(0.0, 9.0 * time, 0.0), blast.gun);
    let edge = blast_radius * (1.0 + 0.4 * lumps);
    let fading = 1.0 - smoothstep(0.5 * blast_time, blast_time, blast.since);
    return fading * saturate(0.5 + (edge - away) / smoke_spacing);
}

/// Returns the fraction of air replaced at `point` by the strongest cannon blast there.
/// The result ranges from 0 (no blast reaches it) to 1 (all the air is replaced).
/// Pass the active blasts in `window`. Give `point` in metres and simulation `time` in seconds.
@must_use
public fn strongest_blast(window: ptr<storage, SmokeWindow>, point: vec3f, time: f32) -> f32 {
    var strongest = 0.0;
    for (var i = 0u; i < window.blast_count; i++) {
        strongest = max(strongest, blast_share(window.blasts[i], point, time));
    }
    return strongest;
}

/// Returns the air velocity relative to the wind at `point` after all active jets pass through.
/// Pass `air` relative to the wind and `wind` relative to the scene, both in m/s. Use the
/// simulation time in seconds for `time`.
@must_use
public fn blown_air(window: ptr<storage, SmokeWindow>, air: vec3f, point: vec3f, wind: vec3f, time: f32) -> vec3f {
    var blown = air;
    for (var i = 0u; i < window.blast_count; i++) {
        let blast = window.blasts[i];
        blown = mix(blown, blast.velocity - wind, blast_share(blast, point, time));
    }
    return blown;
}

/// Returns the gas and its expansion rate in cell volumes per second after adding and burning
/// powder at `point`. Pass simulation time `time` and step length `dt` in seconds. The four
/// channels of `gas` are smoke density, temperature above ambient in kelvin, fuel and the
/// fraction of oxygen used, in that order.
@must_use
public fn burnt_smoke(window: ptr<storage, SmokeWindow>, gas: vec4f, point: vec3f, time: f32, dt: f32) -> FireStep {
    // Where blasts overlap, use the strongest one to replenish smoke, heat and fuel.
    let share = strongest_blast(window, point, time);
    let content = max(gas, share * vec4f(blast_smoke, blast_heating, blast_fuel, 0.0));

    // Burn the powder for one step, then let the smoke thin and cool.
    let burnt = fire_step(content, smoke_ambient, powder, dt);
    return FireStep(vec4f(gas_fade(burnt.gas.xy, smoke_material, dt), burnt.gas.zw), burnt.expansion);
}

/// Returns true if the cell has a smoke density of at least `least_smoke`
/// or is at least 1 K warmer than the surrounding air.
///
/// Pass the four channels from `burnt_smoke`. Only density and temperature
/// matter here. Once the guns finish releasing gas, use this check across
/// the grid to decide when to stop drawing and simulating smoke.
@must_use
public fn is_smoky(gas: vec4f) -> bool {
    return gas.x >= least_smoke || gas.y >= least_heating;
}

/// Returns the low and high corners of the grid in scene coordinates, in metres.
@must_use
public fn window_box(window: ptr<storage, SmokeWindow>) -> Box_3d_f32 {
    return Box_3d_f32(window.origin, window.origin + smoke_spacing * vec3f(smoke_cells));
}

/// Maps a scene position to grid texture coordinates. Each axis runs from 0 at the low face
/// to 1 at the high face. Points outside the grid can give values outside that range.
@must_use
public fn window_uv(window: ptr<storage, SmokeWindow>, point: vec3f) -> vec3f {
    return (point - window.origin) / (smoke_spacing * vec3f(smoke_cells));
}

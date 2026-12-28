//! Share settings for the fire, burn fuel and find the colour of glowing smoke. The ball
//! and camera work as in `smoke_scene`. Positions are in metres. The ground is at
//! `y = 0` and positive y points up.

import gale_gpu::effects::ember::{blackbody_brightness, blackbody_colour};
import gale_gpu::effects::fire::{FireMaterial, FireStep, fire_step};
import gale_gpu::solvers::gas::{gas_fade, gas_open};
import nibe_gpu::noise::gradient::gradient_noise_3d;
import package::gas_grid::is_outer;
import package::smoke_scene::{SmokeStep, solid_surface};

/// Settings for one step of the fire simulation. In `demo/fire_box.js`, `writeStep`
/// writes 192 bytes. The `fire` settings start at byte 160.
public struct FireSettings {
    /// Grid, air, ball and burner settings. Each step refills a ball of fuel around
    /// `source`. The fire ignores `source_smoke`.
    air: SmokeStep,
    /// Centre of a new fireball in world coordinates.
    puff: vec3f,
    /// Fireball radius in metres. Set this to zero except on steps that supply new fuel
    /// to the fireball.
    puff_radius: f32,
    /// Amount of fuel in the burner and each new fireball. Above 1, the extra fuel can
    /// burn only as fresh air mixes in.
    fuel: f32,
    /// Fraction of oxygen missing from the new fuel, from 0 to 1. Values below 1 let the
    /// fuel ignite sooner and push the air harder.
    used_air: f32,
    /// Ignition temperature, burn rate, heat, soot and cooling.
    @align(16) fire: FireMaterial,
}

/// A single light source that represents the glow from one block of the grid.
public struct Lamp {
    /// Centre of the glow in world coordinates. Brighter parts of the block count more.
    position: vec3f,
    /// Half the block width in metres. This keeps the light from getting too bright near
    /// the centre.
    reach: f32,
    /// Light sent in each direction, in linear RGB. For a surface facing the lamp, divide
    /// by the squared distance to estimate how much light reaches it. Close to the lamp,
    /// `reach` softens the light.
    light: vec3f,
}

/// Lamp counts along x, y and z, in that order.
public const lamp_counts = vec3u(4, 6, 4);

/// One lamp per block gives 4 × 6 × 4 = 96 lamps across the grid.
public const lamp_total = 96u;

/// Returns the light in linear RGB that `lamp` casts on a surface at `point`. The unit vector
/// `normal` points out from the surface.
@must_use
public fn lamp_light(lamp: Lamp, point: vec3f, normal: vec3f) -> vec3f {
    let offset = lamp.position - point;
    let squared = dot(offset, offset) + lamp.reach * lamp.reach;
    return lamp.light * (max(dot(offset, normal), 0.0) * inverseSqrt(squared) / squared);
}

// Distance in metres from the origin to halfway between the centre and the edge of the texture
// that holds the light on the ground.
const ground_middle = 6.0;

/// Returns the place in the ground light texture for the ground at `(x, z)` in metres. The texture
/// covers the whole ground from 0 to 1, with the finest detail around the origin.
@must_use
public fn ground_uv(place: vec2f) -> vec2f {
    return 0.5 + 0.5 * place / (abs(place) + ground_middle);
}

/// Returns the `(x, z)` position in metres for a place in the ground light texture. Undoes
/// `ground_uv`. Keep `uv` between 0 and 1, but not at either end.
@must_use
public fn ground_place(uv: vec2f) -> vec2f {
    let along = 2.0 * uv - 1.0;
    return ground_middle * along / (1.0 - abs(along));
}

/// Air temperature in kelvin. Add it to the heating to get the temperature used by
/// `glow`.
public const ambient = 285.0;

/// Returns the world position in metres. Measure `point` from the grid origin in cell
/// widths.
@must_use
public fn world_position(air: SmokeStep, point: vec3f) -> vec3f {
    return air.origin + air.spacing * point;
}

/// Adds fuel and burns it for one step in `cell`. Returns the updated gas and its
/// expansion rate in cell volumes per second.
///
/// Pass `gas` after moving it. Its channels hold smoke density, temperature above the
/// surrounding air in kelvin, fuel and the fraction of oxygen used, in that order. Only
/// the open part of a cell holds gas. Outside cells stay empty.
@must_use
public fn burn_cell(settings: FireSettings, gas: texture_3d<f32>, cell: vec3u) -> FireStep {
    if is_outer(cell, textureDimensions(gas)) {
        return FireStep(vec4f(0.0), 0.0);
    }

    // Refill the burner and any new fireball. Even where fuel barely covers a cell, give
    // it the full heat so a small fire can start.
    let air = settings.air;
    let centre = world_position(air, vec3f(cell) + 0.5);
    let share = max(
        fuel_share(air, centre, air.source, air.source_radius),
        fuel_share(air, centre, settings.puff, settings.puff_radius),
    );
    let heating = select(0.0, air.source_heating, share > 0.0);
    let fresh = vec4f(0.0, heating, share * settings.fuel, share * settings.used_air);
    let content = max(textureLoad(gas, cell, 0), fresh);

    // Burn the fuel and let the smoke fade. Scale the gas and its expansion by the open
    // fraction of the cell.
    let step = fire_step(content, air.material.ambient, settings.fire, air.dt);
    let faded = vec4f(gas_fade(step.gas.xy, air.material, air.dt), step.gas.zw);
    let open = gas_open(solid_surface(air, centre).distance, air.spacing);
    return FireStep(open * faded, open * step.expansion);
}

// Estimate how much of the cell at `centre` the fuel covers, from 0 to 1. The ball has an
// uneven edge that fades over two cells. A radius of zero or less supplies no fuel.
fn fuel_share(air: SmokeStep, centre: vec3f, middle: vec3f, radius: f32) -> f32 {
    // The noise stays below 0.87, so the ball never reaches further than 1.44 times its radius.
    let away = distance(centre, middle);
    if radius <= 0.0 || away > 1.44 * radius {
        return 0.0;
    }
    let lumps = gradient_noise_3d(2.2 * centre / radius - vec3f(0.0, 1.7 * air.time, 0.0), 7u);
    return saturate(0.5 * (radius * (1.0 + 0.5 * lumps) - away) / air.spacing);
}

/// Returns the light from thick smoke in linear RGB. Pass `heating` in kelvin above the
/// surrounding air. The smoke gives off no light below 800 K and has brightness 1 at 1700
/// K.
@must_use
public fn glow(heating: f32) -> vec3f {
    let temperature = ambient + heating;
    return blackbody_colour(temperature) * blackbody_brightness(temperature, 1700.0);
}

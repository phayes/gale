//! Simulate fireballs and large, rolling fires by burning fuel in a grid of gas.
//!
//! Call `fire_step` once per cell to burn fuel and update the smoke and temperature.
//! Use `gale_gpu::solvers::gas` to move the gas through the grid. For a candle or campfire,
//! `gale_gpu::effects::flame` costs much less to run.
//!
//! ```wesl
//! import gale_gpu::effects::fire::{FireMaterial, FireStep, fire_step};
//!
//! // Burn a mixture of petrol vapour and air, about 290 K (17 °C) before it catches fire.
//! fn burn(gas: vec4f, dt: f32) -> FireStep {
//!     return fire_step(gas, 290.0, FireMaterial(700.0, 6.0, 1900.0, 1.0, 0.15), dt);
//! }
//! ```
//!
//! ### Store the gas in each cell
//!
//! Store four values at the centre of each cell, for example in an `rgba16float` texture.
//! Move all four with the air. Set them all to zero for clean air at the surrounding temperature.
//!
//! - `x` holds the smoke density. Most of the smoke is soot, which glows when hot.
//! - `y` holds the heating in kelvin. Add it to the surrounding air temperature to get the
//!   gas temperature.
//! - `z` holds the amount of fuel. One unit needs all the oxygen in an equal mass of fresh air
//!   to burn completely.
//! - `w` tells you how much oxygen the fire has used. It ranges from 0 for fresh air to 1 when
//!   no oxygen remains.
//!
//! ### Start a fireball
//!
//! Fill a ball with about 7 units of fuel per cell. Add enough heat to raise the gas above
//! the ignition temperature. Set `w` to about 0.2 for a sudden swell or to 1 for a fire that
//! starts only at the surface. Keep filling the ball for about a quarter of a second so the
//! first swell doesn't blow all the fuel away.
//!
//! Once the fuel uses up the oxygen inside the ball, it can burn only where it mixes with
//! fresh air. This keeps the fireball rolling and burning as it rises.
//!
//! ### Let the gas expand
//!
//! Hot gas takes up more space. To make room for it, call `fire_step` before the pressure
//! updates in `gale_gpu::solvers::gas`. Subtract each cell's `expansion` from its net
//! outflow (how much more air leaves than enters) before adjusting pressure. The pressure
//! then pushes air out at the rate the gas expands.
//!
//! A sudden fire needs more pressure updates than smoke. Start with 24 pairs per time step,
//! updating cells whose coordinates add up to an even number first, then those with an odd sum.
//! `gale_gpu::solvers::gas` describes a faster way that updates whole blocks. With it, correct a
//! coarse grid before each pair of passes and use two pairs per step. One pair is enough about a
//! second after the last explosion.
//!
//! The solver treats hot gas as if it weighed as much as cold air, so a fireball rises too
//! slowly. Try increasing gravity to as much as twice its real value.
//!
//! ### Draw the fire
//!
//! At each sample along a view ray, estimate the fraction of light the smoke blocks.
//! Multiply that fraction by both `blackbody_colour` and `blackbody_brightness` from
//! `gale_gpu::effects::ember`. Use the gas temperature in kelvin for both functions.
//! Cold smoke then looks dark and hot soot glows.

import gale_gpu::effects::ember::ember_cool;
import nibe_gpu::math::float::stable::expm1_f32;

/// Settings that control when fuel ignites, what it releases and how quickly the gas cools.
public struct FireMaterial {
    /// Fuel burns only above this temperature in kelvin. Use a positive value. Try 700 K.
    ignition: f32,
    /// Nonnegative burn rate per second. Zero stops burning. At a positive rate `r`, about 37%
    /// of the fuel that has enough oxygen to burn remains after `1 / r` seconds.
    burn_rate: f32,
    /// Temperature rise in kelvin per unit of fuel burned. Use a nonnegative value. Try 1900 K.
    heat: f32,
    /// Smoke density from burning one unit of fuel, measured after the smoke cools to the
    /// surrounding air temperature. Must be nonnegative.
    soot: f32,
    /// Rate of heat loss through radiation, from 0 to 1,000 per second. In cold air, gas at
    /// 1000 K initially loses about `1000 * cooling` kelvin per second. At 2000 K it loses
    /// heat 16 times as fast.
    cooling: f32,
}

/// The updated gas in one cell and the expansion rate to use when adjusting pressure.
public struct FireStep {
    /// The new smoke density, heating in kelvin, fuel and fraction of oxygen used, in that order.
    gas: vec4f,
    /// Average expansion rate in cell volumes per second. Multiply by `dt` to get the natural
    /// log of the ratio of final to initial volume. A negative rate means the gas shrank.
    expansion: f32,
}

/// Burns fuel in one cell for `dt` seconds, then cools the gas and returns a `FireStep`.
///
/// Pass the surrounding air temperature in kelvin as `ambient`. It must be positive.
/// Set the four components of `gas` in this order.
///
/// - `gas.x` is the smoke density.
/// - `gas.y` is the gas temperature minus `ambient`, in kelvin. It must stay above `-ambient`.
/// - `gas.z` is the amount of fuel. It must be nonnegative.
/// - `gas.w` is the fraction of oxygen already used, from 0 to 1.
///
/// Fuel burns only when `ambient + gas.y` exceeds `fire.ignition`. Burning stops when either
/// fuel or oxygen runs out. Fresh air has enough oxygen to raise the temperature by at most
/// `fire.heat` kelvin before cooling.
///
/// Expansion thins the smoke and contraction makes it denser. Neither changes the proportions
/// of fuel and used air. For the next step, pass the returned `gas` back in.
///
/// Keep temperatures at or below 100,000 K, including the temperature just after burning.
/// Use a time step from 0 to 100,000 seconds. At zero, the gas stays unchanged and expansion
/// is zero. Choose a step short enough for cooling to take several steps. Long steps cool hot
/// gas too quickly, though never below the surrounding air temperature.
///
/// If you store `gas` as `rgba16float`, rounding can leave `gas.w` unchanged as the last 1% or so
/// of oxygen burns. The same oxygen can then burn fuel again. Set `fire.cooling` above zero
/// to keep the gas from heating up indefinitely.
@must_use
public fn fire_step(gas: vec4f, ambient: f32, fire: FireMaterial, dt: f32) -> FireStep {
    if dt <= 0.0 {
        return FireStep(gas, 0.0);
    }

    // Apply the burn rate only to the fuel that the remaining oxygen can burn.
    let before = ambient + gas.y;
    let burnable = max(min(gas.z, 1.0 - gas.w), 0.0);
    let burnt = select(0.0, burnable * -expm1_f32(-fire.burn_rate * dt), before > fire.ignition);

    // At constant pressure, volume is proportional to temperature in kelvin. The logarithm
    // of the volume ratio lets us add changes across steps.
    let after = ember_cool(before + fire.heat * burnt, ambient, fire.cooling, dt);
    let expansion = log(after / before) / dt;

    // The old smoke density applies at `before` and the new soot density at `ambient`.
    // Convert both to densities at the final temperature.
    let smoke = (gas.x * before + fire.soot * burnt * ambient) / after;
    return FireStep(vec4f(smoke, after - ambient, gas.z - burnt, gas.w + burnt), expansion);
}

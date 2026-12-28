//! Draw drifting ground mist and let it fill in tracks left by moving objects.
//!
//! Use `mist_density` anywhere you need undisturbed mist. Simulate just the area around
//! the player with `gale_gpu::solvers::gas` so the mist parts as they walk and curls
//! into their wake.
//!
//! This example uses metres, a constant wind in metres per second and time in seconds.
//!
//! ```wesl
//! import gale_gpu::effects::mist::{MistLayer, mist_density};
//!
//! // The layer is 0.5 m deep with patches about 2 m across.
//! const layer = MistLayer(1.0, 0.5, 0.6, 2.0, 0.1);
//!
//! // Supply the ground height directly below the sample. Positive y points up.
//! fn mist_at(position: vec3f, ground: f32, wind: vec3f, time: f32) -> f32 {
//!     return mist_density(position.xz, position.y - ground, wind.xz * time, layer);
//! }
//! ```
//!
//! For a changing wind, accumulate `wind.xz * dt` each step and pass the total as
//! `drift`.
//!
//! ### Simulate the player's wake
//!
//! Centre a shallow grid on the player. For example, 128 × 16 × 128 cells at 1/8 m per
//! cell cover 16 m × 2 m × 16 m including outside air. Follow the steps in
//! `gale_gpu::solvers::gas` with these changes.
//!
//! Fill the grid with `mist_density` at startup. Refresh the outside air with that
//! density every step so the wind brings fresh mist into the grid.
//!
//! For `gas_lift`, subtract the local `mist_density` from the simulated density. This
//! keeps undisturbed mist in balance. Air in a cleared track rises and nearby mist flows
//! in. Using the full density makes the whole layer sink and spill out of the grid. Try
//! a `weight` of 0.3.
//!
//! Use `mist_refill` in place of `gas_fade`. Pass the local `mist_density` as `normal`.
//!
//! Keep swirl weak and apply it only where `length(spin)` exceeds about 1 per second.
//! This helps prevent ripples in still air. To balance the flow in a shallow grid, start
//! with 4 pairs of even and odd pressure passes and a relaxation of 1.5. If you update the
//! pressure in blocks, as `gale_gpu::solvers::gas` suggests, one pair of passes is enough.
//!
//! Undisturbed mist needs no simulation. When nothing has moved through the grid for a while and
//! the last tracks have closed, stop the steps and draw `mist_density` alone.
//!
//! ### Move the grid with the player
//!
//! Shift the grid by whole cells. For each destination `cell`, find the same location in
//! the previous grid.
//!
//! `old_cell = cell + corner_now - corner_before`
//!
//! Each corner is the grid's lowest cell, counted in cells from the world origin. If
//! `old_cell` lies in the previous grid, use it for `gas_move_velocity` and
//! `gas_departure` and write the results at `cell`. Fill new cells with the wind and
//! `mist_density`. Leave the pressure texture in place.
//!
//! Keep a face velocity only if the face touches an inner cell both before and after the
//! shift. Set other faces to the wind velocity. Otherwise the same air can accelerate
//! repeatedly at the edge when the grid moves with a strong wind.
//!
//! Draw undisturbed mist beyond the grid. Blend it with the simulation over the last few
//! cells to hide the boundary.
//!
//! ### Limits
//!
//! The layer follows the terrain at a constant depth. It won't drain downhill or pool in
//! hollows.
//!
//! Choose patches at least four cells across. The grid smooths out smaller features,
//! including small eddies, so slow objects can leave smooth tracks.

import nibe_gpu::noise::gradient::gradient_noise_2d;

/// Sets the shape and recovery rate of ground mist. Use one length unit throughout.
public struct MistLayer {
    /// Target ground density. Use a nonnegative value. The average over many patches is
    /// typically within about 5% of this value.
    density: f32,
    /// Height in length units where density falls to about 37% of its ground value. At
    /// twice this height about 2% remains. Must be positive.
    depth: f32,
    /// Contrast between patches, from 0 for uniform mist to 1 for dense patches
    /// separated by clear gaps.
    patchiness: f32,
    /// Typical distance across a patch, in length units. Must be positive.
    patch_size: f32,
    /// Recovery rate per second. Use zero to disable recovery or a positive value to
    /// leave about 37% of a disturbance after `1 / refill` seconds.
    refill: f32,
}

/// Returns the undisturbed mist density at a point. The result is nonnegative and
/// decreases with height. Points below ground use the ground density.
///
/// Give the horizontal coordinates in `position` and the distance above the local ground
/// in `height`. Pass the total displacement due to wind along the same two horizontal
/// axes as `drift`. Use the layer's length unit for all three.
///
/// Keep each component of `position - drift` within 60,000 patch widths of zero. Beyond
/// that distance, patch edges can lose their smoothness.
@must_use
public fn mist_density(position: vec2f, height: f32, drift: vec2f, layer: MistLayer) -> f32 {
    let share = max(height, 0.0) / layer.depth;
    let even = layer.density * exp(-share * share);

    // At full patchiness, noise below -0.5 clears the mist completely.
    let noise = gradient_noise_2d((position - drift) / layer.patch_size, 0x6d697374u);
    return even * max(1.0 + 2.0 * layer.patchiness * noise, 0.0);
}

/// Returns the density after `dt` seconds of recovery. Cleared tracks fill in and excess
/// mist disperses. Mist already at its normal density stays unchanged.
///
/// Pass the current `density`, the local `mist_density` as `normal` and a nonnegative
/// `dt`. With a constant target and recovery rate, splitting the interval into shorter
/// steps changes the result only by rounding.
@must_use
public fn mist_refill(density: f32, normal: f32, layer: MistLayer, dt: f32) -> f32 {
    return normal + (density - normal) * exp(-layer.refill * dt);
}

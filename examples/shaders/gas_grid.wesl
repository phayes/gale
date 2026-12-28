//! Identify the edges of a smoke or mist grid and strengthen small swirls inside it.

import gale_gpu::solvers::gas::{GasMaterial, gas_swirl};
import nibe_gpu::diff::stencil::central_gradient_3d;

/// Returns true for cells reserved for outside air. Give the cell counts in `dims`. The
/// first layer and last two layers on each axis hold outside air, so use at least four
/// cells per axis.
@must_use
public fn is_outer(cell: vec3u, dims: vec3u) -> bool {
    return any(cell == vec3u(0)) || any(cell + 2 >= dims);
}

/// Returns one flag for each face at the low x, y and z sides of `cell`, in that order.
/// A true flag means the face borders at least one inner cell.
///
/// An outside cell can store a speed on the boundary. Reset only faces marked false to
/// the wind speed each step.
@must_use
public fn touches_inside(cell: vec3u, dims: vec3u) -> vec3<bool> {
    let within = (cell >= vec3u(1)) & (cell + 2 < dims);
    let along = (cell >= vec3u(1)) & (cell + 1 < dims);
    return along & vec3(within.y && within.z, within.x && within.z, within.x && within.y);
}

/// Returns a step of one cell in the positive direction along axis 0 (x), 1 (y) or 2
/// (z).
@must_use
public fn step_along(axis: u32) -> vec3u {
    return vec3u(vec3(0u, 1u, 2u) == vec3u(axis));
}

/// Returns the acceleration in m/s² through the low x, y and z faces of `cell`. It
/// strengthens small swirls that the grid tends to smooth away. Outside cells contribute
/// zero.
///
/// Supply `spin` from `measure_spin` and a positive cell width `spacing` in metres. Set
/// `weakest` to the minimum curl strength in inverse seconds. A positive threshold keeps
/// tiny rounding errors from growing into ripples in calm air. The push starts above
/// this threshold and reaches full strength after a further `max(weakest, 1e-6)` inverse
/// seconds. Zero allows all nonzero curls.
@must_use
public fn swirl_push(
    spin: texture_3d<f32>,
    cell: vec3u,
    spacing: f32,
    weakest: f32,
    material: GasMaterial,
) -> vec3f {
    // Average the contributions on either side of each face. At index zero the outside
    // cell supplies both values.
    let below = vec3u(max(vec3i(cell) - 1, vec3i(0)));
    let own = swirl_at(spin, cell, spacing, weakest, material);
    return 0.5 * vec3f(
        own.x + swirl_at(spin, vec3u(below.x, cell.yz), spacing, weakest, material).x,
        own.y + swirl_at(spin, vec3u(cell.x, below.y, cell.z), spacing, weakest, material).y,
        own.z + swirl_at(spin, vec3u(cell.xy, below.z), spacing, weakest, material).z,
    );
}

/// Returns how far a view ray can jump ahead without missing any gas, or zero if there may be
/// gas around `uv`. Use it to draw gas without sampling the empty parts of its grid.
///
/// Pass `cover` from `cover_gas` with a sampler that interpolates linearly. Give the sample
/// position `uv` from 0 to 1 across the grid. The result is a multiple of `uv_step`, the change
/// in `uv` for one step along the ray.
@must_use
public fn empty_ahead(cover: texture_3d<f32>, smooth_sampler: sampler, uv: vec3f, uv_step: vec3f) -> f32 {
    // Find the eight nearest texels. Any gas in them makes their average positive.
    let dims = vec3f(textureDimensions(cover));
    let place = uv * dims - 0.5;
    let low = floor(place);
    if textureSampleLevel(cover, smooth_sampler, (low + 1.0) / dims, 0.0).x > 0.0 {
        return 0.0;
    }

    // Stop where the ray leaves the space between those texels.
    let step = uv_step * dims;
    let still = abs(step) < vec3f(1e-9);
    let left = select(low, low + 1.0, step > vec3f(0.0)) - place;
    let steps = select(left / select(step, vec3f(1.0), still), vec3f(1e9), still);
    return max(min(min(steps.x, steps.y), steps.z), 0.0);
}

// Compute the swirl acceleration at the cell centre in m/s².
fn swirl_at(spin: texture_3d<f32>, cell: vec3u, spacing: f32, weakest: f32, material: GasMaterial) -> vec3f {
    let own = textureLoad(spin, cell, 0);
    if is_outer(cell, textureDimensions(spin)) || own.w <= weakest {
        return vec3f(0.0);
    }
    let x = step_along(0);
    let y = step_along(1);
    let z = step_along(2);
    let growth = central_gradient_3d(
        textureLoad(spin, cell - x, 0).w,
        textureLoad(spin, cell + x, 0).w,
        textureLoad(spin, cell - y, 0).w,
        textureLoad(spin, cell + y, 0).w,
        textureLoad(spin, cell - z, 0).w,
        textureLoad(spin, cell + z, 0).w,
        vec3f(spacing),
    );
    let strength = min((own.w - weakest) / max(weakest, 1e-6), 1.0);
    return strength * gas_swirl(own.xyz, growth, spacing, material);
}

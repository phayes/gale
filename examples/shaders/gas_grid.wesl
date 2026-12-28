//! Strengthen small swirls in a smoke or mist grid.

import gale_gpu::solvers::gas::{GasMaterial, gas_is_outside, gas_swirl};
import nibe_gpu::diff::stencil::central_gradient_3d;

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

// Compute the swirl acceleration at the cell centre in m/s².
fn swirl_at(spin: texture_3d<f32>, cell: vec3u, spacing: f32, weakest: f32, material: GasMaterial) -> vec3f {
    let own = textureLoad(spin, cell, 0);
    if gas_is_outside(cell, textureDimensions(spin)) || own.w <= weakest {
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

//! **Deprecated.** Find the pressure that balances airflow without shared workgroup memory.
//!
//! Use `gas_balance` wherever the WGSL feature `unrestricted_pointer_parameters` is available.
//! This fallback will be removed once
//! [wgpu supports the feature](https://github.com/gfx-rs/wgpu/issues/5158).
//!
//! Run `relax_cells` twice per update, first with `parity` set to 0 and then to 1. Swap pressure
//! textures after each pass. Start with 8 updates per step for smoke and mist, or 24 for an
//! explosion.

import gale_gpu::solvers::gas::gas_is_outside;
import nibe_gpu::numerics::poisson::relax_poisson_3d;
import package::gas_grid::step_along;

// Positive cell width in metres. Match the width used to move the gas.
override spacing = 1.0;

// Set `parity` to 0 for cells where x + y + z is even and 1 for cells where it is odd.
override parity: u32 = 0;

// Multiply each pressure change by this factor. Use a value from 1 up to but excluding 2.
override relaxation = 1.7;

// RGB gives the open fraction of the low x, y and z faces.
// A wall gives 0 and a fully open face gives 1.
@group(0) @binding(5) var walls: texture_3d<f32>;
// Net flow out of the cell minus the flow needed for expansion, in cell volumes per second.
@group(0) @binding(6) var outflow: texture_3d<f32>;
@group(0) @binding(7) var pressure: texture_3d<f32>;

@group(0) @binding(13) var pressure_out: texture_storage_3d<r32float, write>;

// Update the selected cells and copy the previous pressure everywhere else.
@compute @workgroup_size(4, 4, 4)
fn relax_cells(@builtin(global_invocation_id) cell: vec3u) {
    var updated = textureLoad(pressure, cell, 0).x;
    let is_chosen = (cell.x + cell.y + cell.z) % 2u == parity;
    if is_chosen && !gas_is_outside(cell, textureDimensions(pressure)) {
        var low: vec3f;
        var high: vec3f;
        var high_open: vec3f;
        for (var axis = 0u; axis < 3u; axis++) {
            let next = step_along(axis);
            low[axis] = textureLoad(pressure, cell - next, 0).x;
            high[axis] = textureLoad(pressure, cell + next, 0).x;
            high_open[axis] = textureLoad(walls, cell + next, 0)[axis];
        }
        updated = relax_poisson_3d(
            updated,
            low,
            high,
            textureLoad(walls, cell, 0).xyz,
            high_open,
            textureLoad(outflow, cell, 0).x,
            vec3f(spacing),
            relaxation,
        );
    }
    textureStore(pressure_out, cell, vec4f(updated));
}

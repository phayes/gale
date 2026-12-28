//! Find the pressure that balances the air entering and leaving each cell.
//!
//! Run these passes between `measure_outflow` and `release` in `gas_passes`. Swap pressure
//! textures after each update on the same grid. Keep the fine grid pressure for the next step.
//!
//! For smoke and mist, run `relax_blocks` twice with shifts of 0 and 4.
//!
//! For fire, use a coarser grid so pressure changes travel farther in each pass.
//!
//! 1. Run `gather_error` to measure the remaining imbalance and clear the coarse pressure.
//! 2. Run `relax_coarse` twice with shifts of 0 and 4.
//! 3. Run `correct_blocks` with shift 0, then `relax_blocks` with shift 4.
//!
//! Match texture sizes within each grid. See `gale_gpu::solvers::gas_pressure` for grid sizes
//! and `demo/gas_grid.js` for the full sequence.
//!
//! This shader requires the WGSL feature `unrestricted_pointer_parameters`. For `gather_error`,
//! set `WORKGROUP_SIZE` to 64 and `SCRATCH_SIZE` to 256 words. For the other passes, use 256
//! invocations and 1064 words.

import gale_gpu::solvers::gas_pressure::{
    GasPressureCells,
    GasPressureSettings,
    gas_pressure_correct,
    gas_pressure_gather,
    gas_pressure_relax,
    gas_pressure_relax_coarse
};
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};

// Positive cell width in metres. Match the width used to move the gas.
override spacing = 1.0;

// Shift blocks by 4 cells on the second pass so neighbours across a block boundary can
// update together. Use 0 on the first pass.
override shift: u32 = 0;

// Updates per cell in one pass. Use 4 for the fine grid and 8 for the coarse grid.
override sweeps: u32 = 4;

// Multiply each pressure change by this factor. Use a value from 1 up to but excluding 2.
// Try 1.5 to reach a balance in fewer updates.
override relaxation = 1.5;

// On the fine grid, RGB gives the open fraction of the low x, y and z faces.
// A wall gives 0 and a fully open face gives 1. Coarse face weights can exceed 1.
@group(0) @binding(5) var walls: texture_3d<f32>;
// Net flow out of the cell minus the flow needed for expansion, in cell volumes per second.
@group(0) @binding(6) var outflow: texture_3d<f32>;
@group(0) @binding(7) var pressure: texture_3d<f32>;
// Pressure to add from the coarse grid.
@group(0) @binding(9) var correction: texture_3d<f32>;

@group(0) @binding(12) var outflow_out: texture_storage_3d<r32float, write>;
@group(0) @binding(13) var pressure_out: texture_storage_3d<r32float, write>;
@group(0) @binding(14) var walls_out: texture_storage_3d<rgba16float, write>;

fn pressure_settings() -> GasPressureSettings {
    return GasPressureSettings(spacing, shift, sweeps, relaxation);
}

fn store_pressure(updated: GasPressureCells) {
    for (var i = 0; i < 2; i++) {
        if updated.in_grid[i] {
            textureStore(pressure_out, updated.first + vec3i(0, 0, i), vec4f(updated.pressure[i]));
        }
    }
}

// Update the pressure in one block of cells.
@compute @workgroup_size(WORKGROUP_SIZE)
fn relax_blocks(@builtin(workgroup_id) group: vec3u, ctx: WorkgroupContext) {
    store_pressure(gas_pressure_relax(walls, outflow, pressure, pressure_settings(), group, ctx));
}

// Combine each group of 4 × 4 × 4 fine cells into one coarse cell. Record the open faces
// and remaining net outflow, then set the coarse pressure to zero.
@compute @workgroup_size(WORKGROUP_SIZE)
fn gather_error(@builtin(workgroup_id) group: vec3u, ctx: WorkgroupContext) {
    let cell = gas_pressure_gather(walls, outflow, pressure, spacing, group, ctx);
    if ctx.index == 0u {
        textureStore(walls_out, group, vec4f(cell.walls, 0.0));
        textureStore(outflow_out, group, vec4f(cell.outflow));
        textureStore(pressure_out, group, vec4f(0.0));
    }
}

// Update the pressure in one block of the coarse grid.
@compute @workgroup_size(WORKGROUP_SIZE)
fn relax_coarse(@builtin(workgroup_id) group: vec3u, ctx: WorkgroupContext) {
    store_pressure(gas_pressure_relax_coarse(walls, outflow, pressure, pressure_settings(), group, ctx));
}

// Add the coarse correction before updating this block of fine cells.
@compute @workgroup_size(WORKGROUP_SIZE)
fn correct_blocks(@builtin(workgroup_id) group: vec3u, ctx: WorkgroupContext) {
    store_pressure(gas_pressure_correct(walls, outflow, pressure, correction, pressure_settings(), group, ctx));
}

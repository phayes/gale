// For the fine grid alone, run `relax` with shift 0 and again with shift 4.
// To correct pressure over larger distances, run `gather`, then `relax_coarse` with shifts 0
// and 4. Finish with `correct` at shift 0 and `relax` at shift 4.
//
// Set `WORKGROUP_SIZE` to 64 for `gather` and 256 for the pressure updates.
// For `correct`, set `SCRATCH_SIZE` to 1064 words.

import gale_gpu::solvers::gas::{gas_inner_faces, gas_is_outside};
import gale_gpu::solvers::gas_pressure::{
    GasPressureCells,
    GasPressureSettings,
    gas_pressure_correct,
    gas_pressure_gather,
    gas_pressure_relax,
    gas_pressure_relax_coarse
};
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};

override shift: u32 = 0;
override sweeps: u32 = 4;

@group(0) @binding(0) var walls: texture_3d<f32>;
@group(0) @binding(1) var outflow: texture_3d<f32>;
@group(0) @binding(2) var pressure: texture_3d<f32>;
@group(0) @binding(3) var correction: texture_3d<f32>;
@group(0) @binding(4) var pressure_out: texture_storage_3d<r32float, write>;
@group(0) @binding(5) var outflow_out: texture_storage_3d<r32float, write>;
@group(0) @binding(6) var walls_out: texture_storage_3d<rgba16float, write>;

// Open every face next to an inner cell. Give each inner cell a net outflow of 1 cell volume per
// second.
@compute @workgroup_size(4, 4, 4)
fn prepare(@builtin(global_invocation_id) cell: vec3u) {
    let dims = textureDimensions(walls_out);
    if all(cell < dims) {
        textureStore(walls_out, cell, vec4f(vec3f(gas_inner_faces(cell, dims)), 0.0));
        textureStore(outflow_out, cell, vec4f(select(1.0, 0.0, gas_is_outside(cell, dims)), 0.0, 0.0, 0.0));
    }
}

fn store(updated: GasPressureCells) {
    for (var i = 0; i < 2; i++) {
        if updated.in_grid[i] {
            textureStore(pressure_out, updated.first + vec3i(0, 0, i), vec4f(updated.pressure[i]));
        }
    }
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn relax(@builtin(workgroup_id) group: vec3u, ctx: WorkgroupContext) {
    let settings = GasPressureSettings(0.0625, shift, sweeps, 1.5);
    store(gas_pressure_relax(walls, outflow, pressure, settings, group, ctx));
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn gather(@builtin(workgroup_id) group: vec3u, ctx: WorkgroupContext) {
    let cell = gas_pressure_gather(walls, outflow, pressure, 0.0625, group, ctx);
    if ctx.index == 0u {
        textureStore(walls_out, group, vec4f(cell.walls, 0.0));
        textureStore(outflow_out, group, vec4f(cell.outflow));
        textureStore(pressure_out, group, vec4f(0.0));
    }
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn relax_coarse(@builtin(workgroup_id) group: vec3u, ctx: WorkgroupContext) {
    let settings = GasPressureSettings(0.0625, shift, sweeps, 1.5);
    store(gas_pressure_relax_coarse(walls, outflow, pressure, settings, group, ctx));
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn correct(@builtin(workgroup_id) group: vec3u, ctx: WorkgroupContext) {
    let settings = GasPressureSettings(0.0625, shift, sweeps, 1.5);
    store(gas_pressure_correct(walls, outflow, pressure, correction, settings, group, ctx));
}

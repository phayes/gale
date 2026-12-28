//! Measure the cost of updating sheets as they settle in still air. Run `count_step` from
//! `benchmark_tiles` before each update. Each workgroup handles one sheet and skips it while it
//! sleeps.

import gale_gpu::dynamics::particle::{ParticleState_3d, particle_step_3d};
import gale_gpu::dynamics::rest::{rest_asleep, rest_phase, rest_settling};
import gale_gpu::effects::cloth::{
    ClothMaterial,
    cloth_advance,
    cloth_begin,
    cloth_count,
    cloth_end,
    cloth_finish,
    cloth_flat_position,
    cloth_load,
    cloth_ok,
    cloth_pinned,
    cloth_predict,
    cloth_rectangle,
    cloth_relax_xpbd,
    cloth_share_pins,
    cloth_solved,
    cloth_store
};
import package::benchmark_tiles::{keep_awake, moved};
import package::scene::gravity;
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};

@group(0) @binding(1) var<storage, read_write> points: array<ParticleState_3d>;

const columns = 32u;
const rows = 16u;

// The benchmark page changes this to compare accuracy with cost.
override steps_per_frame: u32 = 10;

// Movement above `least_speed` in metres per second keeps the sheet awake. Set a negative threshold
// to disable sleep. `patience` counts consecutive quiet updates before settling.
override least_speed: f32 = 0.01;
const patience = 30u;

// One invocation chooses the phase so the entire workgroup updates or skips the sheet together.
var<workgroup> shared_phase: u32;

@compute @workgroup_size(WORKGROUP_SIZE)
fn step_sheets(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    if ctx.index == 0u {
        shared_phase = rest_phase(atomicLoad(&moved[0]), atomicLoad(&moved[1u + group.x]), patience);
    }
    let phase = workgroupUniformLoad(&shared_phase);
    if phase == rest_asleep {
        return;
    }
    let first = group.x * columns * rows;
    if phase == rest_settling {
        for (var point = ctx.index; point < columns * rows; point += WORKGROUP_SIZE) {
            points[first + point].velocity = vec3f(0.0);
        }
        return;
    }

    // Start flat and tilted to one side, held along the first column.
    var cloth = cloth_begin(columns, rows, cloth_rectangle(vec2f(1.55, 0.75)), ctx);
    for (var point = ctx.index; point < cloth_count(cloth); point += WORKGROUP_SIZE) {
        var state = points[first + point];
        if all(state.position == vec3f(0.0)) {
            let flat = cloth_flat_position(cloth, point);
            state.position = vec3f(0.5 * flat.x, -0.866 * flat.x, flat.y);
        }
        cloth_store(cloth, point, state, point % columns == 0u);
    }
    cloth_share_pins(cloth, ctx);

    let dt = 1.0 / 60.0 / f32(steps_per_frame);
    let material = ClothMaterial(0.8, 1e-6, 1e-4, 3e-2, 0.0);
    for (var step = 0u; step < steps_per_frame; step++) {
        for (var point = ctx.index; point < cloth_count(cloth); point += WORKGROUP_SIZE) {
            let moving = particle_step_3d(cloth_load(cloth, point), gravity, vec3f(0.0), 2.0, dt);
            cloth_predict(cloth, point, moving.velocity, dt);
        }
        cloth_relax_xpbd(cloth, material, dt, ctx);
        for (var point = ctx.index; point < cloth_count(cloth); point += WORKGROUP_SIZE) {
            let solved = cloth_solved(cloth, point);
            var velocity = (solved - cloth_load(cloth, point).position) / dt;
            if cloth_pinned(cloth, point) {
                velocity = vec3f(0.0);
            }
            cloth_finish(cloth, point, ParticleState_3d(solved, velocity));
        }
        cloth = cloth_advance(cloth);
    }
    if cloth_ok(cloth) {
        for (var point = ctx.index; point < cloth_count(cloth); point += WORKGROUP_SIZE) {
            points[first + point] = cloth_load(cloth, point);
            if length(points[first + point].velocity) > least_speed {
                keep_awake(group.x);
            }
        }
    }
    cloth_end(cloth, ctx);
}

//! Measure the cost of updating ropes as they settle in still air. Run `count_step` from
//! `benchmark_tiles` before each update. Each workgroup handles one rope and skips it while it
//! sleeps.

import gale_gpu::collision::solid::{Solid_3d, solid_disturbs_3d};
import gale_gpu::dynamics::particle::{ParticleState_3d, particle_step_3d};
import gale_gpu::dynamics::rest::{rest_asleep, rest_awake, rest_phase, rest_settling};
import gale_gpu::effects::rope::{
    RopeMaterial,
    rope_begin,
    rope_end,
    rope_load,
    rope_ok,
    rope_relax_xpbd,
    rope_share_masses,
    rope_store
};
import package::benchmark_tiles::{keep_awake, moved};
import package::scene::gravity;
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};

@group(0) @binding(0) var<uniform> ball: Solid_3d;
@group(0) @binding(1) var<storage, read_write> points: array<ParticleState_3d>;

const points_per_rope = 32u;
const spacing = 0.07;

// The benchmark page changes this to compare accuracy with cost.
override steps_per_frame: u32 = 16;

// Movement above `least_speed` in metres per second keeps the rope awake. Set a negative threshold
// to disable sleep. `patience` counts consecutive quiet updates before settling.
override least_speed: f32 = 0.01;
const patience = 30u;

// One invocation chooses the phase so the entire workgroup updates or skips the rope together.
var<workgroup> shared_phase: u32;

@compute @workgroup_size(WORKGROUP_SIZE)
fn step_ropes(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    if ctx.index == 0u {
        // The ball at its closest could touch any part of the rope, which hangs from the origin.
        const reach = 0.5 * spacing * f32(points_per_rope);
        shared_phase = rest_phase(atomicLoad(&moved[0]), atomicLoad(&moved[1u + group.x]), patience);
        if solid_disturbs_3d(ball, 1.0 / 60.0, vec3f(0.0, -reach, 0.0), reach, least_speed) {
            shared_phase = rest_awake;
            keep_awake(group.x);
        }
    }
    let phase = workgroupUniformLoad(&shared_phase);
    if phase == rest_asleep {
        return;
    }
    let slot = group.x * points_per_rope + ctx.index;
    let has_point = ctx.index < points_per_rope;
    let is_tied = ctx.index == 0u;
    if phase == rest_settling {
        if has_point {
            points[slot].velocity = vec3f(0.0);
        }
        return;
    }

    // Start 30 degrees to one side.
    var state = ParticleState_3d(vec3f(0.0), vec3f(0.0));
    if has_point {
        state = points[slot];
    }
    if all(state.position == vec3f(0.0)) {
        state.position = spacing * f32(ctx.index) * vec3f(-0.5, -0.866, 0.0);
    }

    let dt = 1.0 / 60.0 / f32(steps_per_frame);
    let rope = rope_begin(points_per_rope, ctx);
    let masses = rope_share_masses(rope, select(10.0, 0.0, is_tied), ctx);
    for (var step = 0u; step < steps_per_frame; step++) {
        let velocity = particle_step_3d(state, gravity, vec3f(0.0), 2.0, dt).velocity;
        rope_store(rope, ctx.index, select(state.position + velocity * dt, vec3f(0.0), is_tied));
        rope_relax_xpbd(rope, masses, RopeMaterial(spacing, 0.0, 0.02), dt, ctx);
        if has_point && !is_tied {
            let solved = rope_load(rope, ctx.index);
            state = ParticleState_3d(solved, (solved - state.position) / dt);
        }
    }
    if rope_ok(rope) && has_point {
        points[slot] = state;
        if length(state.velocity) > least_speed {
            keep_awake(group.x);
        }
    }
    rope_end(rope, ctx);
}

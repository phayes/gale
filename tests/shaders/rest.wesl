// Assign one rope to each workgroup. Once the rope settles in still air, skip updates until a
// moving ball comes near.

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
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};

struct Settings {
    ball: Solid_3d,
    step: u32,
}

@group(0) @binding(0) var<uniform> settings: Settings;
@group(0) @binding(1) var<storage, read_write> points: array<ParticleState_3d>;
@group(0) @binding(2) var<storage, read_write> last_moved: array<atomic<u32>>;

const dt = 1.0 / 600.0;

var<workgroup> shared_phase: u32;

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    // One invocation decides for all, since they must take the same branch.
    if ctx.index == 0u {
        if solid_disturbs_3d(settings.ball, dt, vec3f(0.0, -1.0, 0.0), 1.0, 0.01) {
            atomicStore(&last_moved[group.x], settings.step);
        }
        shared_phase = rest_phase(settings.step, atomicLoad(&last_moved[group.x]), 300u);
    }
    let phase = workgroupUniformLoad(&shared_phase);
    let slot = group.x * WORKGROUP_SIZE + ctx.index;
    if phase == rest_settling {
        points[slot].velocity = vec3f(0.0);
    }
    if phase != rest_awake {
        return;
    }

    let is_tied = ctx.index == 0u;
    let state = points[slot];
    let velocity = particle_step_3d(state, vec3f(0.0, -9.8, 0.0), vec3f(0.0), 1.0, dt).velocity;
    let rope = rope_begin(WORKGROUP_SIZE, ctx);
    let masses = rope_share_masses(rope, select(10.0, 0.0, is_tied), ctx);
    rope_store(rope, ctx.index, select(state.position + velocity * dt, state.position, is_tied));
    rope_relax_xpbd(rope, masses, RopeMaterial(0.05, 0.0, 0.02), dt, ctx);
    if rope_ok(rope) {
        let solved = rope_load(rope, ctx.index);
        let new_velocity = (solved - state.position) / dt;
        points[slot] = ParticleState_3d(solved, new_velocity);
        if length(new_velocity) > 0.01 {
            atomicStore(&last_moved[group.x], settings.step);
        }
    }
    rope_end(rope, ctx);
}

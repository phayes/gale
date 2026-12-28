//! Advance the soft objects by one simulation step. Dispatch one workgroup per
//! object along x. Each workgroup updates up to 1024 surface points.
//!
//! Set `restart` to 1 on the first step to place the objects, then to 0 to let
//! them fall. Swap `old_poses` and `new_poses` after each step so every object
//! checks collisions against the same snapshot of the scene.
//!
//! Use a browser with the WGSL feature `unrestricted_pointer_parameters`. Set
//! `WORKGROUP_SIZE` to at least 128 and `SCRATCH_SIZE` to four 32-bit words per
//! invocation when creating the pipeline.

import gale_gpu::collision::contact::contact_project_3d;
import gale_gpu::collision::surface::{SurfaceSample_3d, surface_nearest_3d};
import gale_gpu::constraints::shape_match::{
    ShapePose_3d,
    ShapeSums_3d,
    shape_match_add_3d,
    shape_match_goal_3d,
    shape_match_pull_3d,
    shape_match_rest_inverse_3d,
    shape_match_rigid_3d,
    shape_match_stretchy_3d
};
import gale_gpu::dynamics::particle::{ParticleState_3d, particle_step_3d};
import gale_gpu::effects::soft_body::soft_body_total;
import package::soft_scene::{
    GroupPose,
    RestPoint,
    SoftShape,
    SoftStep,
    group_share,
    group_surface,
    meeting_surface,
    most_groups,
    nearest_with_ground,
    objects,
    start_pose
};
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};

@group(0) @binding(0) var<uniform> shapes: array<SoftShape, objects>;
@group(0) @binding(1) var<uniform> settings: SoftStep;
@group(0) @binding(2) var<storage> rest_points: array<RestPoint>;
@group(0) @binding(3) var<storage, read_write> points: array<ParticleState_3d>;
@group(0) @binding(4) var<storage> old_poses: array<GroupPose>;
@group(0) @binding(5) var<storage, read_write> new_poses: array<GroupPose>;

// Downward acceleration in metres per second squared.
const gravity = vec3f(0.0, -9.8, 0.0);
// Rate per second at which air resistance slows moving points.
const air_drag = 0.15;
// Friction coefficient for sliding against the floor or another object.
const friction = 0.6;
// Maximum distance in metres to push a point out of a surface in one step.
const max_correction = 0.004;
// Fraction of local velocity differences to smooth out each step to reduce ripples.
const surface_damping = 0.3;
// Reset the object if any group centre travels beyond this radius in metres from the origin.
const furthest = 6.0;

// Radius in metres of the patch the pointer grabs on the original shape.
const grip_radius = 0.14;
// Extra weight given to the grabbed point when fitting the group so the rest follows.
const grip_weight = 200.0;

// Minimum number of GPU invocations that share the work for one object.
const smallest_workgroup = 128u;
// Space each invocation needs for its share of a 1024-point object.
const points_per_invocation = 1024u / smallest_workgroup;

// Reject smaller workgroups at pipeline creation. Division by zero signals that
// an invocation could receive more points than its arrays can hold.
override has_enough_invocations: u32 = 1u / u32(WORKGROUP_SIZE >= smallest_workgroup);

// Bits of the largest speed of any point.
var<workgroup> fastest: atomic<u32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn step_objects(ctx: WorkgroupContext, @builtin(workgroup_id) id: vec3u) {
    _ = has_enough_invocations;
    let object = id.x;
    let shape = shapes[object];
    let dt = settings.dt;

    // Predict where each point will move under gravity and air resistance.
    var moved: array<vec3f, points_per_invocation>;
    var goals: array<vec3f, points_per_invocation>;
    for (var i = 0u; ctx.index + i * WORKGROUP_SIZE < shape.points; i++) {
        let slot = shape.first_point + ctx.index + i * WORKGROUP_SIZE;
        let state = ParticleState_3d(points[slot].position, calmed_velocity(object, slot));
        moved[i] = state.position + dt * particle_step_3d(state, gravity, vec3f(0.0), air_drag, dt).velocity;
    }

    // Find the position and rotation that best fit each group's new points.
    // Blend the targets of neighbouring groups where they share a point.
    var is_lost = false;
    for (var group = 0u; group < shape.groups; group++) {
        let pose_slot = object * most_groups + group;
        var part = ShapeSums_3d();
        for (var i = 0u; ctx.index + i * WORKGROUP_SIZE < shape.points; i++) {
            let rest = rest_points[shape.first_point + ctx.index + i * WORKGROUP_SIZE].position;
            part = shape_match_add_3d(part, moved[i], rest, point_mass(object, group, rest));
        }
        let sums = soft_body_total(part, ctx);
        let rigid = shape_match_rigid_3d(sums);

        // The original shape stays the same until the pointer grabs or drops something.
        var rest_inverse = old_poses[pose_slot].rest_inverse;
        if settings.refit != 0u {
            rest_inverse = original_shape(object, group, ctx);
        }
        let pose = shape_match_stretchy_3d(sums, rigid, rest_inverse, settings.stretch);

        for (var i = 0u; ctx.index + i * WORKGROUP_SIZE < shape.points; i++) {
            let rest = rest_points[shape.first_point + ctx.index + i * WORKGROUP_SIZE].position;
            let pulled = shape_match_pull_3d(moved[i], pose, rest, settings.softness * shape.softness, dt);

            // Rotate the grabbed patch with the group as it follows the pointer.
            let carried = settings.goal + rigid.axes * (rest - settings.spot);
            goals[i] += group_share(shape, group, rest) * mix(pulled, carried, grip(object, rest));
        }

        // All invocations found the same pose. Only the first needs to save it.
        is_lost = is_lost || distance(rigid.centre, vec3f(0.0)) > furthest;
        if ctx.index == 0u {
            new_poses[pose_slot] = GroupPose(rigid, old_poses[pose_slot].now, rest_inverse, 0.0);
        }
    }

    // Finish reading neighbouring velocities before any invocation writes new ones.
    storageBarrier();

    // Resolve the deepest overlap at each point and apply friction as it slides.
    for (var i = 0u; ctx.index + i * WORKGROUP_SIZE < shape.points; i++) {
        let slot = shape.first_point + ctx.index + i * WORKGROUP_SIZE;
        let surface = nearest_with_ground(goals[i], other_objects(object, goals[i]));
        points[slot] = contact_project_3d(goals[i], points[slot].position, 0.0, surface, friction, max_correction, dt);
        atomicMax(&fastest, bitcast<u32>(length(points[slot].velocity)));
    }

    // Save the speed of the fastest point, so that the page can tell when everything rests. The
    // bits of positive numbers sort like the numbers themselves.
    workgroupBarrier();
    if ctx.index == 0u {
        new_poses[object * most_groups].fastest = bitcast<f32>(atomicLoad(&fastest));
    }

    if settings.restart != 0u || is_lost {
        let start = start_pose(shape);
        for (var i = 0u; ctx.index + i * WORKGROUP_SIZE < shape.points; i++) {
            let slot = shape.first_point + ctx.index + i * WORKGROUP_SIZE;
            points[slot] = ParticleState_3d(shape_match_goal_3d(start, rest_points[slot].position), vec3f(0.0));
        }
        if ctx.index == 0u {
            for (var group = 0u; group < shape.groups; group++) {
                let slot = object * most_groups + group;
                new_poses[slot] = GroupPose(start, start, new_poses[slot].rest_inverse, 0.0);
            }
        }
    }
}

// Mass of a point when fitting `group`. Gripped points count for much more.
fn point_mass(object: u32, group: u32, rest: vec3f) -> f32 {
    return group_share(shapes[object], group, rest) * (1.0 + grip_weight * grip(object, rest));
}

// Describe the original shape of a group for `shape_match_stretchy_3d`. All invocations of the
// workgroup must call this together.
fn original_shape(object: u32, group: u32, ctx: WorkgroupContext) -> mat3x3f {
    let shape = shapes[object];
    var part = ShapeSums_3d();
    for (var i = 0u; ctx.index + i * WORKGROUP_SIZE < shape.points; i++) {
        let rest = rest_points[shape.first_point + ctx.index + i * WORKGROUP_SIZE].position;
        part = shape_match_add_3d(part, rest, rest, point_mass(object, group, rest));
    }
    return shape_match_rest_inverse_3d(soft_body_total(part, ctx));
}

// Smooth out ripples by nudging each point's velocity towards its neighbours'
// average. Account for the group's rotation so the smoothing preserves spin.
fn calmed_velocity(object: u32, slot: u32) -> vec3f {
    let shape = shapes[object];
    let rest = rest_points[slot];
    var velocity = vec3f(0.0);
    var middle = vec3f(0.0);
    for (var i = 0u; i < 4u; i++) {
        velocity += 0.25 * points[rest.around[i]].velocity;
        middle += 0.25 * rest_points[rest.around[i]].position;
    }

    // Estimate how much of the velocity difference comes from turning together.
    var turning = vec3f(0.0);
    for (var group = 0u; group < shape.groups; group++) {
        let pose = old_poses[object * most_groups + group];
        let change = (pose.now.axes - pose.before.axes) * (middle - rest.position);
        turning += group_share(shape, group, rest.position) * change / settings.dt;
    }
    return mix(points[slot].velocity, velocity - turning, surface_damping);
}

// Returns how closely a point follows the pointer. The grip fades from 1 near
// the grabbed spot to 0 at the edge of the patch and on all other objects.
fn grip(object: u32, rest: vec3f) -> f32 {
    if settings.held != object {
        return 0.0;
    }
    return 1.0 - smoothstep(0.4 * grip_radius, grip_radius, distance(rest, settings.spot));
}

// Find the contact with the smallest signed distance at `point`, excluding the
// object itself. A negative distance indicates overlap.
fn other_objects(object: u32, point: vec3f) -> SurfaceSample_3d {
    const nothing = SurfaceSample_3d(1e9, vec3f(0.0), vec3f(0.0));
    let own = object_surface(object, point);
    var nearest = nothing;
    for (var other = 0u; other < objects; other++) {
        if other != object {
            nearest = surface_nearest_3d(nearest, meeting_surface(own, object_surface(other, point)));
        }
    }
    return nearest;
}

// Sample the closest section of the object using its pose from the previous step.
fn object_surface(object: u32, point: vec3f) -> SurfaceSample_3d {
    var nearest = group_surface(shapes[object], 0u, old_poses[object * most_groups], point, settings.dt);
    for (var group = 1u; group < shapes[object].groups; group++) {
        let pose = old_poses[object * most_groups + group];
        nearest = surface_nearest_3d(nearest, group_surface(shapes[object], group, pose, point, settings.dt));
    }
    return nearest;
}

//! Describe the soft objects and find where they touch each other or the floor.
//!
//! Each object starts as a rounded box. A group of surface points moves together
//! and tends to recover its original shape. The worm bends because neighbouring
//! groups can turn independently while sharing points.
//!
//! Positions are in metres, with y pointing up from the floor at y = 0.

import gale_gpu::collision::surface::{SurfaceSample_3d, surface_from_grad_3d, surface_nearest_3d};
import gale_gpu::constraints::shape_match::{ShapePose_3d, shape_match_goal_3d};
import nibe_gpu::sdf::gradient::sdf_rounded_box_grad_3d;
import nibe_gpu::sdf::primitives::sdf_rounded_box_3d;
import nibe_gpu::transforms::quaternion::{quat_from_rotation_vector, quat_rotate};

/// Number of entries in `SHAPES` in `demo/soft_shapes.js`.
public const objects = 4u;
/// Group slots per object in each pose buffer. Match `MOST_GROUPS` in `demo/soft_shapes.js`.
public const most_groups = 5u;

/// Size, material and starting pose of a soft object. `demo/soft_shapes.js` writes one
/// `SoftShape` per object. All local coordinates refer to the original, undeformed box
/// with its centre at the origin.
public struct SoftShape {
    /// Distance from the centre to each face in metres, including the rounded edges.
    half_size: vec3f,
    /// Corner radius in metres. Use a positive value up to the smallest half-size.
    radius: f32,
    /// Initial position of the centre in the scene, in metres.
    start: vec3f,
    /// Softness in seconds. Larger values let the object sag more and wobble more slowly.
    softness: f32,
    /// Initial rotation about the centre. The vector points along the axis of rotation
    /// and its length gives the angle in radians. Zero leaves the box upright.
    turn: vec3f,
    /// Index where this object's points begin in both `rest_points` and `points`.
    first_point: u32,
    /// Linear RGB colour before lighting.
    colour: vec3f,
    /// Number of surface points to simulate, up to 1024.
    points: u32,
    /// Number of groups along the local x axis, from 1 to `most_groups`. To let the
    /// object bend, use several groups and make `half_size.x` larger than `radius`.
    groups: u32,
    /// Translucency from 0 to 1. Higher values make thin edges glow and the surface glossier.
    clear: f32,
}

/// Controls that `demo/soft.js` sends to all objects for one simulation step.
public struct SoftStep {
    /// Target position of the grabbed point in the scene, in metres.
    goal: vec3f,
    /// Time to advance in seconds. Use a positive, fixed step.
    dt: f32,
    /// Grabbed point in the object's original local coordinates, in metres.
    spot: vec3f,
    /// Index of the object being dragged, or `0xffffffff` when the pointer holds nothing.
    held: u32,
    /// Nonnegative multiplier for each object's `softness`. Zero gives the strongest pull.
    softness: f32,
    /// Fraction of the current squash, stretch and shear to keep in the target shape,
    /// from 0 for the original proportions to 1 for the full deformation.
    stretch: f32,
    /// Set to 1 to reset all objects to their starting poses with zero velocity, or 0 to continue.
    restart: u32,
    /// Set to 1 on the first step and whenever `held` or `spot` changes, or 0 otherwise.
    refit: u32,
}

/// A surface point and its neighbours before the object starts moving.
public struct RestPoint {
    /// Offset from the original box centre in metres.
    position: vec3f,
    /// Indices into the shared point buffers, in anticlockwise order as seen from outside.
    /// At a corner with only three neighbours, repeat the third index.
    around: vec4u,
}

/// Two successive positions and orientations of a group, used to measure its motion.
public struct GroupPose {
    /// Pose at the end of the latest step.
    now: ShapePose_3d,
    /// Pose one step earlier. Both poses are equal after a reset.
    before: ShapePose_3d,
    /// Describes the group's original shape. The result of `shape_match_rest_inverse_3d`.
    rest_inverse: mat3x3f,
    /// Speed of the object's fastest point in metres per second. Only stored for the first group
    /// of each object.
    fastest: f32,
}

/// Returns how strongly `group` influences the local point `rest`, from 0 to 1.
/// Use a zero-based group index. Between neighbouring group centres, the weights
/// change linearly and add up to 1. Beyond either end, the end group has full weight.
@must_use
public fn group_share(shape: SoftShape, group: u32, rest: vec3f) -> f32 {
    if shape.groups == 1u {
        return 1.0;
    }
    let reach = shape.half_size.x - shape.radius;
    let gap = abs(clamp(rest.x, -reach, reach) - group_middle(shape, group));
    return saturate(1.0 - gap / group_spacing(shape));
}

/// Returns the signed distance in metres from the local point `rest` to the rounded
/// section assigned to `group`. The distance is negative inside the section and zero
/// on its surface. Together the sections cover the original shape.
@must_use
public fn group_distance(shape: SoftShape, group: u32, rest: vec3f) -> f32 {
    let part = group_part(shape, group);
    return sdf_rounded_box_3d(rest - vec3f(part.middle, 0.0, 0.0), part.half_size, shape.radius);
}

/// Returns a sphere around the rounded section of `group`, in scene coordinates: its
/// centre in `xyz` and its radius in `w`, in metres. Use a pose whose axes describe only
/// rotation.
@must_use
public fn group_bounds(shape: SoftShape, group: u32, pose: ShapePose_3d) -> vec4f {
    let part = group_part(shape, group);
    let centre = shape_match_goal_3d(pose, vec3f(part.middle, 0.0, 0.0));
    return vec4f(centre, length(part.half_size - shape.radius) + shape.radius);
}

/// Converts a scene position in metres to the group's original local coordinates.
/// Use a pose whose axes describe only rotation, without stretch or shear.
@must_use
public fn to_rest(pose: ShapePose_3d, point: vec3f) -> vec3f {
    return transpose(pose.axes) * (point - pose.centre) + pose.rest_centre;
}

/// Samples the rounded section for `group` at a scene position `point` in metres.
/// Returns the signed distance in metres (negative inside), outward surface normal
/// and velocity at `point` in metres per second. Use two rigid poses separated by
/// `dt` seconds, with `dt` positive.
@must_use
public fn group_surface(shape: SoftShape, group: u32, pose: GroupPose, point: vec3f, dt: f32) -> SurfaceSample_3d {
    let rest = to_rest(pose.now, point);
    let part = group_part(shape, group);
    let grad = sdf_rounded_box_grad_3d(rest - vec3f(part.middle, 0.0, 0.0), part.half_size, shape.radius);
    let velocity = (point - shape_match_goal_3d(pose.before, rest)) / dt;
    return surface_from_grad_3d(vec4f(grad.x, pose.now.axes * grad.yzw), velocity);
}

/// Returns a contact surface that lets two overlapping objects share the correction.
/// Sample `own` and `other` at the same scene point. A negative distance means the
/// point has crossed the halfway surface and lies inside the other object. The
/// contact moves with `other`.
///
/// If the outward normals point nearly the same way, the result has a zero normal
/// and the solver skips the contact.
@must_use
public fn meeting_surface(own: SurfaceSample_3d, other: SurfaceSample_3d) -> SurfaceSample_3d {
    let across = 0.5 * (other.normal - own.normal);
    let steepness = length(across);
    if steepness < 0.1 {
        return SurfaceSample_3d(other.distance, vec3f(0.0), other.velocity);
    }

    // Keep a positive gap while the point is still outside the other object.
    let halfway = 0.5 * (other.distance - own.distance) / steepness;
    return SurfaceSample_3d(max(halfway, other.distance), across / steepness, other.velocity);
}

/// Returns the floor sample at `point` or `other`, whichever has the smaller signed
/// distance. The deeper overlap wins. The floor wins ties.
@must_use
public fn nearest_with_ground(point: vec3f, other: SurfaceSample_3d) -> SurfaceSample_3d {
    return surface_nearest_3d(SurfaceSample_3d(point.y, vec3f(0.0, 1.0, 0.0), vec3f(0.0)), other);
}

/// Returns the rotation and position that place the original shape in the scene at reset.
@must_use
public fn start_pose(shape: SoftShape) -> ShapePose_3d {
    let turn = quat_from_rotation_vector(shape.turn);
    let axes = mat3x3f(
        quat_rotate(turn, vec3f(1.0, 0.0, 0.0)),
        quat_rotate(turn, vec3f(0.0, 1.0, 0.0)),
        quat_rotate(turn, vec3f(0.0, 0.0, 1.0)),
    );
    return ShapePose_3d(shape.start, vec3f(0.0), axes);
}

// Spacing in metres between adjacent group centres along the original x axis.
fn group_spacing(shape: SoftShape) -> f32 {
    return 2.0 * (shape.half_size.x - shape.radius) / f32(max(shape.groups, 2u) - 1u);
}

// Centre of a group in local x coordinates. A single group sits at the origin.
// For several groups, the outermost centres sit where the rounded ends begin.
fn group_middle(shape: SoftShape, group: u32) -> f32 {
    if shape.groups == 1u {
        return 0.0;
    }
    return f32(group) * group_spacing(shape) - (shape.half_size.x - shape.radius);
}

// A rounded section used for collisions and shadows.
struct Part {
    // Local x coordinate of the section's centre in metres.
    middle: f32,
    // Half the section's dimensions in metres, including its rounded ends.
    half_size: vec3f,
}

// Split the inner box halfway between group centres, then round each section.
// The rounded ends overlap so the sections meet without a gap.
fn group_part(shape: SoftShape, group: u32) -> Part {
    if shape.groups == 1u {
        return Part(0.0, shape.half_size);
    }
    let reach = shape.half_size.x - shape.radius;
    let middle = group_middle(shape, group);
    let low = max(middle - 0.5 * group_spacing(shape), -reach);
    let high = min(middle + 0.5 * group_spacing(shape), reach);
    return Part(0.5 * (low + high), vec3f(0.5 * (high - low) + shape.radius, shape.half_size.yz));
}

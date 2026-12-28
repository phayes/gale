//! Find the nearest surface of a moving ball, capsule or box.
//!
//! Store one `Solid_3d` per shape in your own buffer. Check each shape in turn and keep the
//! nearest surface. Pass the result to any Gale effect that takes a `SurfaceSample_3d`.
//!
//! ```wesl
//! import gale_gpu::collision::solid::{Solid_3d, solid_nearest_3d};
//! import gale_gpu::collision::surface::SurfaceSample_3d;
//!
//! @group(0) @binding(0) var<storage> solids: array<Solid_3d>;
//!
//! // Find the nearest surface among the ground at y = 0 and every shape in the buffer.
//! fn scene(point: vec3f) -> SurfaceSample_3d {
//!     var nearest = SurfaceSample_3d(point.y, vec3f(0.0, 1.0, 0.0), vec3f(0.0));
//!     for (var i = 0u; i < arrayLength(&solids); i++) {
//!         nearest = solid_nearest_3d(solids[i], point, 0.0, nearest);
//!     }
//!     return nearest;
//! }
//! ```
//!
//! For a shared list with a predefined layout, see `gale_gpu::host::scene`.
//!
//! ### Choose a shape
//!
//! Start with a box called the core. Extend it by `radius` in every direction to round its
//! edges and corners. The core can shrink to a line for a capsule or a point for a ball.
//!
//! | Shape | `half_size` | `radius` |
//! |---|---|---|
//! | Ball | `vec3f(0.0)` | its radius |
//! | Capsule along the shape's y axis | `vec3f(0.0, h, 0.0)`, where `2 * h` is the length of the straight part | its radius |
//! | Box with sharp edges | half its size along each axis | 0 |
//! | Box with rounded edges | half its size minus `radius` | how much to round |
//!
//! ### Convert from a physics engine
//!
//! - **Use the velocity at the shape's centre.** Many engines give you the velocity at the
//!   body's centre of mass. If the centres differ, convert the velocity with
//!   `gale_gpu::collision::surface::rigid_point_velocity_3d`.
//! - **Add one record per shape.** Shapes on the same body share its spin. Each has its own
//!   centre and velocity.
//! - **Use right-handed coordinates.** If your engine is left-handed, convert positions,
//!   orientations, velocities and spins first.
//! - **After a teleport, use the velocity after the jump.** Estimating speed from the jump
//!   distance can make the shape knock nearby objects away.
//! - **Keep shapes near the origin.** Positions lose precision with distance. At 1000 length
//!   units, the spacing between positions is about 0.00006 units.

import gale_gpu::collision::surface::{SurfaceSample_3d, rigid_point_velocity_3d, surface_nearest_3d};
import nibe_gpu::sdf::gradient::sdf_box_grad_3d;
import nibe_gpu::sdf::primitives::sdf_box_3d;
import nibe_gpu::transforms::quaternion::{quat_apply_rotation_vector, quat_conjugate, quat_rotate};

/// The size, position, orientation and motion of a ball, capsule or box at one instant. Each
/// shape occupies 80 bytes in a buffer.
public struct Solid_3d {
    /// Centre of the shape in the scene, in length units.
    position: vec3f,
    /// Distance from the core to the surface in length units. Must be zero or greater.
    radius: f32,
    /// A unit quaternion that rotates the shape's axes into scene coordinates. Use
    /// `vec4f(0.0, 0.0, 0.0, 1.0)` for no rotation.
    orientation: vec4f,
    /// Half the core's size along each of the shape's axes, in length units. Each component
    /// must be zero or greater. Set all three to zero for a ball.
    half_size: vec3f,
    /// Velocity at `position` in scene coordinates, in length units per second. A spinning
    /// body's centre of mass may move at a different velocity.
    velocity: vec3f,
    /// Rotation axis in scene coordinates. The vector's length gives the speed in radians
    /// per second. Point your right thumb along `spin`. Your fingers curl in the direction
    /// of rotation.
    spin: vec3f,
}

/// Returns the signed distance from `point` to the surface and the outward normal and
/// velocity at the closest surface point. Give `point` in scene coordinates, in length
/// units.
///
/// Distance is negative inside and positive outside. It is exact apart from rounding. The
/// normal is a unit vector pointing out of the shape.
///
/// When several directions are equally close, the normal follows one of the shape's axes.
/// This happens at a ball's centre or along a capsule's axis. The same fallback can apply
/// within about 1e-15 length units of these points.
@must_use
public fn solid_surface_3d(solid: Solid_3d, point: vec3f) -> SurfaceSample_3d {
    // Measure in the shape's coordinates. Subtract the radius because it extends the core.
    let offset = point - solid.position;
    let core = sdf_box_grad_3d(quat_rotate(quat_conjugate(solid.orientation), offset), solid.half_size);
    let distance = core.x - solid.radius;
    let normal = quat_rotate(solid.orientation, core.yzw);

    // Spin changes the velocity with distance from the rotation axis. Evaluate it at the
    // closest surface point.
    let velocity = rigid_point_velocity_3d(solid.velocity, solid.spin, offset - distance * normal);
    return SurfaceSample_3d(distance, normal, velocity);
}

/// Estimates the shape's position and orientation after `seconds`. A negative value of
/// `seconds` looks back in time. Use this to follow a shape across several steps in one
/// frame.
///
/// This assumes constant velocity and spin. It cannot account for a bounce or teleport. If
/// the shape's centre circles the body's centre of mass, the estimate follows a straight
/// line instead.
///
/// The turn, `length(solid.spin) * abs(seconds)`, must not exceed 2π radians.
@must_use
public fn solid_at_3d(solid: Solid_3d, seconds: f32) -> Solid_3d {
    var moved = solid;
    moved.position += seconds * solid.velocity;
    moved.orientation = quat_apply_rotation_vector(solid.orientation, seconds * solid.spin);
    return moved;
}

/// Returns the sample with the smaller signed distance, keeping `initial` on a tie. To
/// search several shapes at `point`, pass each result to the next call as `initial`.
///
/// Start with the ground or another surface sampled at the same `point`. If there is none,
/// use `gale_gpu::collision::surface::surface_empty_3d`. Inside both objects, the deeper
/// overlap wins because its distance is more negative. Equal depths keep `initial`.
///
/// The search can quickly skip shapes too far away to replace `initial`. To limit the
/// search, give `surface_empty_3d` the largest distance you care about, such as twice the
/// contact radius.
///
/// Set `seconds_ago` to zero to use the shape as given. If the shape describes the end of
/// the frame, pass the seconds remaining after the current step. The limits of `solid_at_3d`
/// apply.
@must_use
public fn solid_nearest_3d(
    solid: Solid_3d,
    point: vec3f,
    seconds_ago: f32,
    initial: SurfaceSample_3d,
) -> SurfaceSample_3d {
    // The whole shape fits inside this ball. If even the ball is too far away, skip the
    // detailed surface test.
    let centre = solid.position - seconds_ago * solid.velocity;
    if distance(point, centre) - solid_bounding_radius_3d(solid) >= initial.distance {
        return initial;
    }
    return surface_nearest_3d(initial, solid_surface_3d(solid_at_3d(solid, -seconds_ago), point));
}

/// Returns whether the shape comes within `reach` of `centre` at any time during the last
/// `seconds`. Use it to find the shapes that matter to a group of points or to a part of a
/// grid. Set `centre` and `reach` to a ball that encloses all of them, plus the largest
/// distance at which a shape matters.
///
/// A negative `seconds` looks ahead by that time instead. Use this to wake something before a
/// shape hits it.
///
/// The result can be true for a moving shape that only passes close by, but it is never false
/// for one that comes within `reach`. For a shape that is still, it is exact apart from
/// rounding. The limits of `solid_at_3d` apply.
@must_use
public fn solid_comes_near_3d(solid: Solid_3d, seconds: f32, centre: vec3f, reach: f32) -> bool {
    // Look at the middle of the interval and add the farthest any part can move from there.
    let size = solid_bounding_radius_3d(solid);
    let travel = 0.5 * abs(seconds) * (length(solid.velocity) + length(solid.spin) * size);
    let far = reach + travel;
    let offset = centre - (solid.position - 0.5 * seconds * solid.velocity);
    if dot(offset, offset) > (far + size) * (far + size) {
        return false;
    }
    let turn = quat_conjugate(solid_at_3d(solid, -0.5 * seconds).orientation);
    return sdf_box_3d(quat_rotate(turn, offset), solid.half_size) - solid.radius <= far;
}

/// Returns whether the shape moves near `centre`, so that something at rest there should wake
/// up. This is true if the shape comes within `reach` of `centre` during the last `seconds` and
/// any part of it moves faster than `speed`. A negative `seconds` looks ahead, as in
/// `solid_comes_near_3d`.
///
/// A shape that lies still never wakes anything, so things can also rest against it. Neither
/// does a shape that you delete or teleport away. Wake what was around it yourself.
@must_use
public fn solid_disturbs_3d(solid: Solid_3d, seconds: f32, centre: vec3f, reach: f32, speed: f32) -> bool {
    let fastest = length(solid.velocity) + length(solid.spin) * solid_bounding_radius_3d(solid);
    return fastest > speed && solid_comes_near_3d(solid, seconds, centre, reach);
}

/// Returns the radius in length units of the smallest ball centred at `solid.position` that
/// encloses the shape. Use it to rule out distant shapes.
@must_use
public fn solid_bounding_radius_3d(solid: Solid_3d) -> f32 {
    return length(solid.half_size) + solid.radius;
}

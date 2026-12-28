//! Test points against moving balls, capsules and boxes, such as the shapes from a game's
//! physics engine.
//!
//! One record, `Solid_3d`, describes every shape. Store your shapes in any buffer you like
//! and keep the nearest surface as you go through them. The result works with every Gale
//! effect that takes a `SurfaceSample_3d`.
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
//! To use a ready-made list instead, see `gale_gpu::host::scene`.
//!
//! ### Choose a shape
//!
//! Each shape is a box, the core, grown by `radius` in every direction. Growing it rounds
//! its edges and corners.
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
//! - **Use the shape's centre, not the centre of mass.** Many engines report the velocity at
//!   the centre of mass. If the shape's centre lies elsewhere, find its velocity with
//!   `gale_gpu::collision::surface::rigid_point_velocity_3d`.
//! - **Split up bodies made of several shapes.** Add one record per shape. They share a spin,
//!   but each has its own position and velocity.
//! - **Use right-handed coordinates.** If your engine is left-handed, convert positions,
//!   orientations, velocities and spins first.
//! - **Give a teleported shape its real velocity.** Don't derive a velocity from the jump, or
//!   the shape will fling away everything it touches.
//! - **Keep shapes near the origin.** At 1000 length units from it, positions are only
//!   accurate to about 0.00006 units.

import gale_gpu::collision::surface::{SurfaceSample_3d, rigid_point_velocity_3d, surface_nearest_3d};
import nibe_gpu::sdf::gradient::sdf_box_grad_3d;
import nibe_gpu::transforms::quaternion::{quat_apply_rotation_vector, quat_conjugate, quat_rotate};

/// A ball, capsule or box and how it moves at one instant. Each record takes up 80 bytes in
/// a buffer.
public struct Solid_3d {
    /// Centre of the shape in the scene, in length units.
    position: vec3f,
    /// How far the shape extends beyond its core, in length units. Must be nonnegative.
    radius: f32,
    /// A unit quaternion that rotates vectors from the shape's axes to the scene's axes.
    /// Use `vec4f(0.0, 0.0, 0.0, 1.0)` when the two sets of axes line up.
    orientation: vec4f,
    /// Half the size of the core along each of the shape's axes, in length units. Each
    /// component must be nonnegative. Use zero for a ball.
    half_size: vec3f,
    /// Velocity at `position` along the scene's axes, in length units per second. This can
    /// differ from the velocity at the body's centre of mass.
    velocity: vec3f,
    /// Points along the rotation axis in the scene. Its length is the speed in radians per
    /// second. Point your right thumb along `spin` and your fingers curl the way the shape turns.
    spin: vec3f,
}

/// Returns the distance from `point` to the shape, the direction out of it and the velocity
/// at the closest point of its surface. Give `point` in the scene, in length units.
///
/// The distance is exact inside and outside, apart from rounding. The normal always has
/// unit length.
///
/// Where several directions are equally good, such as at the centre of a ball or on the axis
/// of a capsule, the normal points along one of the shape's own axes. The same happens within
/// about 1e-15 length units of such a place.
@must_use
public fn solid_surface_3d(solid: Solid_3d, point: vec3f) -> SurfaceSample_3d {
    // Measure to the core along the shape's own axes, then take off the rounding.
    let offset = point - solid.position;
    let core = sdf_box_grad_3d(quat_rotate(quat_conjugate(solid.orientation), offset), solid.half_size);
    let distance = core.x - solid.radius;
    let normal = quat_rotate(solid.orientation, core.yzw);

    // A turning shape moves fastest far from its centre, so use the closest surface point.
    let velocity = rigid_point_velocity_3d(solid.velocity, solid.spin, offset - distance * normal);
    return SurfaceSample_3d(distance, normal, velocity);
}

/// Returns the shape as it will be after `seconds`, or as it was if `seconds` is negative.
/// Use this when an effect takes several steps per frame, so contacts follow the shape.
///
/// The shape keeps its velocity and spin, so the result is wrong if it bounced or teleported
/// in that time. A shape whose centre circles the centre of mass is also only approximate.
///
/// The turn, `length(solid.spin) * abs(seconds)`, must not exceed 2π radians.
@must_use
public fn solid_at_3d(solid: Solid_3d, seconds: f32) -> Solid_3d {
    var moved = solid;
    moved.position += seconds * solid.velocity;
    moved.orientation = quat_apply_rotation_vector(solid.orientation, seconds * solid.spin);
    return moved;
}

/// Returns the nearer of `initial` and the shape, as seen from `point`. Call it for each of
/// your shapes in turn, passing the previous result as `initial`.
///
/// Start with the ground or another surface at the same `point`. If there is none, use
/// `gale_gpu::collision::surface::surface_empty_3d`. When both are equally near, `initial`
/// stays. Inside several shapes, the deepest overlap wins.
///
/// A shape too far away to beat `initial` costs little. To save time, start with
/// `surface_empty_3d` and the largest distance that matters to you, such as twice the contact
/// radius.
///
/// Set `seconds_ago` to zero for the shape as given. For a step that ends before the frame
/// does, pass the time left until the end of the frame. The limits of `solid_at_3d` apply.
@must_use
public fn solid_nearest_3d(
    solid: Solid_3d,
    point: vec3f,
    seconds_ago: f32,
    initial: SurfaceSample_3d,
) -> SurfaceSample_3d {
    // No part of the shape can be nearer than the ball around it, so skip shapes that are
    // clearly too far away.
    let centre = solid.position - seconds_ago * solid.velocity;
    if distance(point, centre) - solid_bounding_radius_3d(solid) >= initial.distance {
        return initial;
    }
    return surface_nearest_3d(initial, solid_surface_3d(solid_at_3d(solid, -seconds_ago), point));
}

/// Returns the radius of the smallest ball around `solid.position` that contains the shape.
/// Use it to skip shapes that are too far away to matter.
@must_use
public fn solid_bounding_radius_3d(solid: Solid_3d) -> f32 {
    return length(solid.half_size) + solid.radius;
}

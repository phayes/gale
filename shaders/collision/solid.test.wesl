// Place the points so distances follow from 3-4-5 triangles and velocities from short
// cross products that are easy to work out by hand.

import gale_gpu::collision::solid::{
    Solid_3d,
    solid_at_3d,
    solid_bounding_radius_3d,
    solid_nearest_3d,
    solid_surface_3d
};
import gale_gpu::collision::surface::{SurfaceSample_3d, surface_empty_3d};
import nibe_gpu::math::float::comparison::approx_eq_abs_vec3f;
import nibe_gpu::transforms::quaternion::quat_rotate;

const tolerance = 1e-5;

// Leave directions unchanged.
const upright = vec4f(0.0, 0.0, 0.0, 1.0);

// Turn x into y, y into z and z into x: a third of a turn about (1, 1, 1).
const cycle = vec4f(0.5, 0.5, 0.5, 0.5);

fn still(half_size: vec3f, radius: f32) -> Solid_3d {
    return Solid_3d(vec3f(0.0), radius, upright, half_size, vec3f(0.0), vec3f(0.0));
}

fn is_near(surface: SurfaceSample_3d, distance: f32, normal: vec3f) -> bool {
    return abs(surface.distance - distance) < tolerance && approx_eq_abs_vec3f(surface.normal, normal, tolerance);
}

// The point is 5 from the centre of a ball of radius 2. At the centre itself the depth is 2
// and the normal falls back to the x axis.
@expects(vec2(true))
fn test_ball() -> vec2<bool> {
    let ball = still(vec3f(0.0), 2.0);
    return vec2(
        is_near(solid_surface_3d(ball, vec3f(3.0, 4.0, 0.0)), 3.0, vec3f(0.6, 0.8, 0.0)),
        is_near(solid_surface_3d(ball, vec3f(0.0)), -2.0, vec3f(1.0, 0.0, 0.0)),
    );
}

// The straight part runs from y = -2 to 2. From its upper end at (0, 2, 0) the first point
// is 5 away, less the radius 1. The second is 0.25 from the axis, so 0.75 deep.
@expects(vec2(true))
fn test_capsule() -> vec2<bool> {
    let capsule = still(vec3f(0.0, 2.0, 0.0), 1.0);
    return vec2(
        is_near(solid_surface_3d(capsule, vec3f(3.0, 6.0, 0.0)), 4.0, vec3f(0.6, 0.8, 0.0)),
        is_near(solid_surface_3d(capsule, vec3f(0.25, 1.0, 0.0)), -0.75, vec3f(1.0, 0.0, 0.0)),
    );
}

// The first point is (3, 4, 0) from the core's corner at (2, 1), so 5 minus the rounding of
// 0.5. The second lies 0.75 below the core's top, plus 0.5 of rounding.
@expects(vec2(true))
fn test_rounded_box() -> vec2<bool> {
    let block = still(vec3f(2.0, 1.0, 1.0), 0.5);
    return vec2(
        is_near(solid_surface_3d(block, vec3f(5.0, 5.0, 0.0)), 4.5, vec3f(0.6, 0.8, 0.0)),
        is_near(solid_surface_3d(block, vec3f(0.0, 0.25, 0.0)), -1.25, vec3f(0.0, 1.0, 0.0)),
    );
}

// The turned box reaches 0.5, 2 and 1 along the scene's x, y and z. The closest surface point
// is (0, 2, 0.5) from the centre. There the spin adds (0, 0, 2) x (0, 2, 0.5) = (-4, 0, 0).
// Measuring at the query point, 1 further up, would give an x velocity of -5.
@expects(vec2(true))
fn test_turned_box_moves_at_the_surface_point() -> vec2<bool> {
    let centre = vec3f(10.0, -20.0, 30.0);
    let block = Solid_3d(centre, 0.0, cycle, vec3f(2.0, 1.0, 0.5), vec3f(1.0, 2.0, 3.0), vec3f(0.0, 0.0, 2.0));
    let surface = solid_surface_3d(block, centre + vec3f(0.0, 3.0, 0.5));
    return vec2(
        is_near(surface, 1.0, vec3f(0.0, 1.0, 0.0)),
        approx_eq_abs_vec3f(surface.velocity, vec3f(-3.0, 2.0, 3.0), tolerance),
    );
}

// Going back 0.5 s at half a turn per second undoes a quarter turn about z. The shape's x
// axis then points along x instead of y. The centre returns by 0.5 * (2, 4, 0).
@expects(vec4(true))
fn test_moving_back_in_time() -> vec4<bool> {
    let now = Solid_3d(vec3f(3.0, 2.0, 1.0), 0.1, cycle, vec3f(1.0), vec3f(2.0, 4.0, 0.0), vec3f(0.0, 0.0, 3.14159265));
    let before = solid_at_3d(now, -0.5);
    return vec4(
        approx_eq_abs_vec3f(before.position, vec3f(2.0, 0.0, 1.0), tolerance),
        approx_eq_abs_vec3f(quat_rotate(before.orientation, vec3f(1.0, 0.0, 0.0)), vec3f(1.0, 0.0, 0.0), tolerance),
        all(before.velocity == now.velocity) && all(before.spin == now.spin),
        before.radius == 0.1 && all(before.half_size == vec3f(1.0)),
    );
}

// A ball of radius 1 at x = 10 moves at 6 m/s. It is 9 from the origin now and was 3 away a
// second ago. The other surface is 5 away, so the ball wins only in the past.
@expects(vec2f(5.0, 3.0))
fn test_nearest_follows_the_shape_in_time() -> vec2f {
    let ball = Solid_3d(vec3f(10.0, 0.0, 0.0), 1.0, upright, vec3f(0.0), vec3f(6.0, 0.0, 0.0), vec3f(0.0));
    let other = SurfaceSample_3d(5.0, vec3f(0.0, 1.0, 0.0), vec3f(0.0));
    return vec2f(
        solid_nearest_3d(ball, vec3f(0.0), 0.0, other).distance,
        solid_nearest_3d(ball, vec3f(0.0), 1.0, other).distance,
    );
}

// The ball moves along z at 7, so that speed shows when it wins. It is 1 away. It loses a tie,
// beats an empty scene and loses to a deeper overlap.
@expects(vec4f(0.0, 7.0, 0.0, 7.0))
fn test_nearest_order() -> vec4f {
    let ball = Solid_3d(vec3f(0.0, 2.0, 0.0), 1.0, upright, vec3f(0.0), vec3f(0.0, 0.0, 7.0), vec3f(0.0));
    let normal = vec3f(1.0, 0.0, 0.0);
    return vec4f(
        solid_nearest_3d(ball, vec3f(0.0), 0.0, SurfaceSample_3d(1.0, normal, vec3f(0.0))).velocity.z,
        solid_nearest_3d(ball, vec3f(0.0), 0.0, surface_empty_3d(2.0)).velocity.z,
        solid_nearest_3d(ball, vec3f(0.0, 1.5, 0.0), 0.0, SurfaceSample_3d(-0.75, normal, vec3f(0.0))).velocity.z,
        solid_nearest_3d(ball, vec3f(0.0, 1.5, 0.0), 0.0, SurfaceSample_3d(-0.25, normal, vec3f(0.0))).velocity.z,
    );
}

// The point lies beyond a corner of the core, 7 from the centre and 3.5 from the corner. The
// rounding takes off 0.5, so the box is exactly 3 away, as near as the ball around it. It must
// beat a surface 3.25 away and lose to one 2.75 away.
@expects(vec2f(3.0, 2.75))
fn test_nearest_reaches_the_far_corner() -> vec2f {
    let box = still(vec3f(2.0, 3.0, 6.0), 0.5);
    let point = vec3f(3.0, 4.5, 9.0);
    return vec2f(
        solid_nearest_3d(box, point, 0.0, surface_empty_3d(3.25)).distance,
        solid_nearest_3d(box, point, 0.0, surface_empty_3d(2.75)).distance,
    );
}

// The core's corner is sqrt(2^2 + 3^2 + 6^2) = 7 from the centre.
@expects(7.5)
fn test_bounding_radius() -> f32 {
    return solid_bounding_radius_3d(still(vec3f(2.0, 3.0, 6.0), 0.5));
}

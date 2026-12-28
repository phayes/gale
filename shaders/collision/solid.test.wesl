// Use 3-4-5 triangles for distances and simple cross products for velocities so the expected
// results are easy to check by hand.

import gale_gpu::collision::solid::{
    Solid_3d,
    solid_at_3d,
    solid_bounding_radius_3d,
    solid_comes_near_3d,
    solid_disturbs_3d,
    solid_nearest_3d,
    solid_surface_3d
};
import gale_gpu::collision::surface::{SurfaceSample_3d, surface_empty_3d};
import nibe_gpu::math::float::comparison::approx_eq_abs_vec3f;
import nibe_gpu::transforms::quaternion::quat_rotate;

const tolerance = 1e-5;

// The shape's axes line up with the scene's axes.
const upright = vec4f(0.0, 0.0, 0.0, 1.0);

// A third of a turn about (1, 1, 1) maps x to y, y to z and z to x.
const cycle = vec4f(0.5, 0.5, 0.5, 0.5);

fn still(half_size: vec3f, radius: f32) -> Solid_3d {
    return Solid_3d(vec3f(0.0), radius, upright, half_size, vec3f(0.0), vec3f(0.0));
}

fn is_near(surface: SurfaceSample_3d, distance: f32, normal: vec3f) -> bool {
    return abs(surface.distance - distance) < tolerance && approx_eq_abs_vec3f(surface.normal, normal, tolerance);
}

// The first point is 5 units from the centre, so it lies 5 − 2 = 3 units outside the ball.
// At the centre the distance is −2 and the normal defaults to positive x.
@expects(vec2(true))
fn test_ball() -> vec2<bool> {
    let ball = still(vec3f(0.0), 2.0);
    return vec2(
        is_near(solid_surface_3d(ball, vec3f(3.0, 4.0, 0.0)), 3.0, vec3f(0.6, 0.8, 0.0)),
        is_near(solid_surface_3d(ball, vec3f(0.0)), -2.0, vec3f(1.0, 0.0, 0.0)),
    );
}

// The straight section runs from y = −2 to y = 2. The first point is 5 units from the top
// cap's centre, so its distance is 5 − 1 = 4. The second is 0.25 from the axis, giving 0.25
// − 1 = −0.75.
@expects(vec2(true))
fn test_capsule() -> vec2<bool> {
    let capsule = still(vec3f(0.0, 2.0, 0.0), 1.0);
    return vec2(
        is_near(solid_surface_3d(capsule, vec3f(3.0, 6.0, 0.0)), 4.0, vec3f(0.6, 0.8, 0.0)),
        is_near(solid_surface_3d(capsule, vec3f(0.25, 1.0, 0.0)), -0.75, vec3f(1.0, 0.0, 0.0)),
    );
}

// The first point is 5 units from the core's edge at (2, 1, 0). Rounding reduces the gap to
// 4.5. The second point lies 0.75 below the core's top, so rounding puts it 1.25 inside.
@expects(vec2(true))
fn test_rounded_box() -> vec2<bool> {
    let block = still(vec3f(2.0, 1.0, 1.0), 0.5);
    return vec2(
        is_near(solid_surface_3d(block, vec3f(5.0, 5.0, 0.0)), 4.5, vec3f(0.6, 0.8, 0.0)),
        is_near(solid_surface_3d(block, vec3f(0.0, 0.25, 0.0)), -1.25, vec3f(0.0, 1.0, 0.0)),
    );
}

// After rotation, the box extends 0.5, 2 and 1 units along x, y and z. At the nearest
// surface point, spin adds (0, 0, 2) × (0, 2, 0.5) = (−4, 0, 0). Adding the centre's
// velocity gives −3 along x. Sampling one unit higher would give −5.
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

// At half a turn per second, going back 0.5 s undoes a quarter turn about z. The shape's x
// axis turns from y back to x. Subtract 0.5 × (2, 4, 0) from the centre's position.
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

// The ball moves along x at 6 m/s. Its centre is at 10 m now and was at 4 m one second ago.
// Subtracting its 1 m radius gives gaps of 9 m and 3 m. Only the earlier gap beats 5 m.
@expects(vec2f(5.0, 3.0))
fn test_nearest_follows_the_shape_in_time() -> vec2f {
    let ball = Solid_3d(vec3f(10.0, 0.0, 0.0), 1.0, upright, vec3f(0.0), vec3f(6.0, 0.0, 0.0), vec3f(0.0));
    let other = SurfaceSample_3d(5.0, vec3f(0.0, 1.0, 0.0), vec3f(0.0));
    return vec2f(
        solid_nearest_3d(ball, vec3f(0.0), 0.0, other).distance,
        solid_nearest_3d(ball, vec3f(0.0), 1.0, other).distance,
    );
}

// A z velocity of 7 identifies the ball. At the origin its distance of 1 ties the first
// sample and beats the empty sample. At y = 1.5 its depth of 0.5 beats 0.25 but loses to
// 0.75.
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

// The corner is 7 units from the centre. The point lies 3.5 units farther along the same
// line. Rounding leaves a gap of 3, exactly the gap to the enclosing ball. The box must beat
// 3.25 and lose to 2.75.
@expects(vec2f(3.0, 2.75))
fn test_nearest_reaches_the_far_corner() -> vec2f {
    let box = still(vec3f(2.0, 3.0, 6.0), 0.5);
    let point = vec3f(3.0, 4.5, 9.0);
    return vec2f(
        solid_nearest_3d(box, point, 0.0, surface_empty_3d(3.25)).distance,
        solid_nearest_3d(box, point, 0.0, surface_empty_3d(2.75)).distance,
    );
}

// A ball leaves a gap of 5 − 1 = 4. The long bar runs along x, so a point 3 above its middle
// has a gap of 2.5, although it lies well inside the ball that encloses the bar. Turning x to
// y leaves a gap of 2 beyond the bar's end and 11.5 beside it.
@expects(vec4(false, true, false, true))
fn test_comes_near_when_still() -> vec4<bool> {
    let ball = still(vec3f(0.0), 1.0);
    let bar = still(vec3f(10.0, 0.5, 0.5), 0.0);
    return vec4(
        solid_comes_near_3d(ball, 0.0, vec3f(5.0, 0.0, 0.0), 3.9),
        solid_comes_near_3d(ball, 0.0, vec3f(5.0, 0.0, 0.0), 4.1),
        solid_comes_near_3d(bar, 0.0, vec3f(0.0, 3.0, 0.0), 2.4),
        solid_comes_near_3d(bar, 0.0, vec3f(0.0, 3.0, 0.0), 2.6),
    );
}

@expects(vec2(true, false))
fn test_comes_near_when_turned() -> vec2<bool> {
    let bar = Solid_3d(vec3f(0.0), 0.0, cycle, vec3f(10.0, 0.5, 0.5), vec3f(0.0), vec3f(0.0));
    return vec2(
        solid_comes_near_3d(bar, 0.0, vec3f(0.0, 12.0, 0.0), 2.1),
        solid_comes_near_3d(bar, 0.0, vec3f(12.0, 0.0, 0.0), 2.1),
    );
}

// The ball moves from x = 0 to x = 10 within the last second and reaches x = 20 in the next.
// A point 3 units beside its path at either end has a gap of 2.
@expects(vec4(true, false, true, false))
fn test_comes_near_while_moving() -> vec4<bool> {
    let ball = Solid_3d(vec3f(10.0, 0.0, 0.0), 1.0, upright, vec3f(0.0), vec3f(10.0, 0.0, 0.0), vec3f(0.0));
    return vec4(
        solid_comes_near_3d(ball, 1.0, vec3f(0.0, 3.0, 0.0), 2.1),
        solid_comes_near_3d(ball, 0.0, vec3f(0.0, 3.0, 0.0), 2.1),
        solid_comes_near_3d(ball, -1.0, vec3f(20.0, 3.0, 0.0), 2.1),
        solid_comes_near_3d(ball, -1.0, vec3f(0.0, 3.0, 0.0), 2.1),
    );
}

// A stationary shape or one below the speed threshold should leave the group asleep even in
// contact. The rotating bar has a stationary centre, but its tips move at about 0.1 × 10 = 1.
@expects(vec4(false, false, true, false))
fn test_disturbs() -> vec4<bool> {
    let still_ball = still(vec3f(0.0), 1.0);
    let ball = Solid_3d(vec3f(0.0), 1.0, upright, vec3f(0.0), vec3f(0.5, 0.0, 0.0), vec3f(0.0));
    let bar = Solid_3d(vec3f(0.0), 0.0, upright, vec3f(10.0, 0.5, 0.5), vec3f(0.0), vec3f(0.0, 0.0, 0.1));
    return vec4(
        solid_disturbs_3d(still_ball, 1.0, vec3f(0.0), 1.0, 0.1),
        solid_disturbs_3d(ball, 1.0, vec3f(0.0), 1.0, 0.6),
        solid_disturbs_3d(bar, 0.1, vec3f(9.0, 1.0, 0.0), 1.0, 0.9),
        solid_disturbs_3d(bar, 0.1, vec3f(9.0, 5.0, 0.0), 1.0, 0.9),
    );
}

// The bar lies along x now. A quarter turn about z earlier, it covered a point on the y axis.
@expects(vec2(true, false))
fn test_comes_near_while_turning() -> vec2<bool> {
    let bar = Solid_3d(vec3f(0.0), 0.0, upright, vec3f(10.0, 0.5, 0.5), vec3f(0.0), vec3f(0.0, 0.0, 1.5707963));
    let point = vec3f(0.0, 9.0, 0.0);
    return vec2(solid_comes_near_3d(bar, 1.0, point, 0.1), solid_comes_near_3d(bar, 0.0, point, 0.1));
}

// The corner is sqrt(2^2 + 3^2 + 6^2) = 7 units from the centre. Rounding adds 0.5.
@expects(7.5)
fn test_bounding_radius() -> f32 {
    return solid_bounding_radius_3d(still(vec3f(2.0, 3.0, 6.0), 0.5));
}

import demo::soft_scene::{
    GroupPose,
    SoftShape,
    group_bounds,
    group_distance,
    group_share,
    group_surface,
    meeting_surface,
    start_pose
};
import gale_gpu::collision::surface::SurfaceSample_3d;
import gale_gpu::constraints::shape_match::{ShapePose_3d, shape_match_goal_3d};
import nibe_gpu::math::float::comparison::{approx_eq_abs_f32, approx_eq_abs_vec3f, approx_eq_abs_vec4f};

const upright = mat3x3f(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
// Rotating 90 degrees about z takes the x axis to y and the y axis to −x.
const quarter_turn = mat3x3f(0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0);

fn shape_with(half_size: vec3f, radius: f32, groups: u32) -> SoftShape {
    return SoftShape(half_size, radius, vec3f(4.0, 5.0, 6.0), 0.02, vec3f(0.0, 0.0, 1.57079633), 0u, vec3f(1.0), 100u, groups, 0.0);
}

// The worm has a radius of 0.1 m. Removing the rounded ends leaves a centre line
// from −0.6 to 0.6 m. Four groups divide that span into three gaps of 0.4 m,
// so their centres lie at −0.6, −0.2, 0.2 and 0.6 m.
fn worm() -> SoftShape {
    return shape_with(vec3f(0.7, 0.1, 0.1), 0.1, 4u);
}

fn shares_at(x: f32) -> vec4f {
    let rest = vec3f(x, 0.1, 0.0);
    return vec4f(
        group_share(worm(), 0u, rest),
        group_share(worm(), 1u, rest),
        group_share(worm(), 2u, rest),
        group_share(worm(), 3u, rest),
    );
}

// At x = 0.1 the point is 0.3 of the 0.4 m from the second centre to the third.
// The third group gets 0.3 / 0.4 = 0.75 and the second gets the remaining 0.25.
// At x = 0.69 the point is beyond the last centre, so the last group gets 1.
@expects(vec2(true))
fn test_group_shares() -> vec2<bool> {
    return vec2(
        approx_eq_abs_vec4f(shares_at(0.1), vec4f(0.0, 0.25, 0.75, 0.0), 1e-5),
        approx_eq_abs_vec4f(shares_at(0.69), vec4f(0.0, 0.0, 0.0, 1.0), 1e-5),
    );
}

// The third group's centre line runs from x = 0 to 0.4, so its middle lies at x = 0.2 and its
// rounded tips 0.2 + 0.1 = 0.3 m from there. The pose maps (0.1, 0, 0) to (1, 2, 3) and turns
// x to y, which puts the middle at (1, 2 + 0.2 − 0.1, 3).
@expects(true)
fn test_group_bounds() -> bool {
    let pose = ShapePose_3d(vec3f(1.0, 2.0, 3.0), vec3f(0.1, 0.0, 0.0), quarter_turn);
    return approx_eq_abs_vec4f(group_bounds(worm(), 2u, pose), vec4f(1.0, 2.1, 3.0, 0.3), 1e-5);
}

// The third group's centre line runs from x = 0 to 0.4. At (0.2, 0.3) the gap
// to its surface is the height minus the radius, 0.3 − 0.1 = 0.2 m.
// The first group's line runs from −0.6 to −0.4. Its nearer end is (−0.4, 0),
// so the gap is sqrt(0.6² + 0.3²) − 0.1 ≈ 0.5708204 m.
// The last tip reaches x = 0.6 + 0.1 = 0.7, leaving 0.9 − 0.7 = 0.2 m.
@expects(vec3(true))
fn test_group_distances() -> vec3<bool> {
    let above = vec3f(0.2, 0.3, 0.0);
    return vec3(
        approx_eq_abs_f32(group_distance(worm(), 2u, above), 0.2, 1e-5),
        approx_eq_abs_f32(group_distance(worm(), 0u, above), 0.5708204, 1e-5),
        approx_eq_abs_f32(group_distance(worm(), 3u, vec3f(0.9, 0.0, 0.0)), 0.2, 1e-5),
    );
}

// The turn puts the box's positive x face on top, with its normal along +y.
// The face is 0.3 m above the centre, so the gap is 0.5 − 0.3 = 0.2 m.
//
// Before the turn, the same local point was 0.5 m to the right of (1, 1.9, 3).
// Moving from (1.5, 1.9, 3) to (1, 2.5, 3) in 0.1 s gives a velocity of
// (−0.5, 0.6, 0) / 0.1 = (−5, 6, 0) m/s.
@expects(vec3(true))
fn test_group_surface_of_turning_box() -> vec3<bool> {
    let shape = shape_with(vec3f(0.3, 0.2, 0.1), 0.05, 1u);
    let now = ShapePose_3d(vec3f(1.0, 2.0, 3.0), vec3f(0.0), quarter_turn);
    let before = ShapePose_3d(vec3f(1.0, 1.9, 3.0), vec3f(0.0), upright);
    let surface = group_surface(shape, 0u, GroupPose(now, before, mat3x3f(), 0.0), vec3f(1.0, 2.5, 3.0), 0.1);
    return vec3(
        approx_eq_abs_f32(surface.distance, 0.2, 1e-5),
        approx_eq_abs_vec3f(surface.normal, vec3f(0.0, 1.0, 0.0), 1e-5),
        approx_eq_abs_vec3f(surface.velocity, vec3f(-5.0, 6.0, 0.0), 1e-4),
    );
}

// Two balls of radius 1 centred at x = 0 and 1.6 overlap from x = 0.6 to 1.
// They meet at (0.6 + 1) / 2 = 0.8. The first ball's tip at x = 1 lies 0.2 m
// past that boundary, so the distance is −0.2 m and the normal points along −x.
// The other ball carries the contact at 7 m/s along +z.
@expects(vec3(true))
fn test_overlapping_objects_meet_halfway() -> vec3<bool> {
    let own = SurfaceSample_3d(0.0, vec3f(1.0, 0.0, 0.0), vec3f(0.0));
    let other = SurfaceSample_3d(-0.4, vec3f(-1.0, 0.0, 0.0), vec3f(0.0, 0.0, 7.0));
    let surface = meeting_surface(own, other);
    return vec3(
        approx_eq_abs_f32(surface.distance, -0.2, 1e-6),
        approx_eq_abs_vec3f(surface.normal, vec3f(-1.0, 0.0, 0.0), 1e-6),
        approx_eq_abs_vec3f(surface.velocity, vec3f(0.0, 0.0, 7.0), 1e-6),
    );
}

// The point has stretched 0.3 m beyond its own surface. The halfway surface is
// (0.3 − 0.1) / 2 = 0.1 m behind it, but the other object is still 0.1 m ahead.
// That positive gap rules out contact.
@expects(true)
fn test_stretched_point_needs_overlap_to_touch() -> bool {
    let own = SurfaceSample_3d(0.3, vec3f(1.0, 0.0, 0.0), vec3f(0.0));
    let other = SurfaceSample_3d(0.1, vec3f(-1.0, 0.0, 0.0), vec3f(0.0));
    return approx_eq_abs_f32(meeting_surface(own, other).distance, 0.1, 1e-6);
}

// Both normals point up. Their difference is zero, so there is no direction
// in which to separate the surfaces. A zero normal tells the solver to skip contact.
@expects(true)
fn test_surfaces_facing_the_same_way_do_not_touch() -> bool {
    let own = SurfaceSample_3d(0.0, vec3f(0.0, 1.0, 0.0), vec3f(0.0));
    let other = SurfaceSample_3d(-0.2, vec3f(0.0, 1.0, 0.0), vec3f(0.0));
    return all(meeting_surface(own, other).normal == vec3f(0.0));
}

// A quarter turn about z maps (2, 1, 0) to (−1, 2, 0). Adding the starting
// centre (4, 5, 6) gives the scene position (3, 7, 6).
@expects(true)
fn test_start_pose_turns_then_moves() -> bool {
    let start = start_pose(worm());
    return approx_eq_abs_vec3f(shape_match_goal_3d(start, vec3f(2.0, 1.0, 0.0)), vec3f(3.0, 7.0, 6.0), 1e-5);
}

import demo::ship_guns::{PartCopy, gun_direction, gun_kick, gun_muzzle, gun_since_fired, gun_slide};

// Place the gun at (5, 3, `along`) on the left (port) side. Its 2 m barrel points along +x.
fn port_gun(along: f32) -> PartCopy {
    return PartCopy(mat3x4f(vec4f(0.0, 0.0, 2.0, 5.0), vec4f(0.0, 2.0, 0.0, 3.0), vec4f(-2.0, 0.0, 0.0, along)), 0u);
}

@expects(vec2(true))
fn test_a_barrel_points_out_over_the_side() -> vec2<bool> {
    let gun = port_gun(-4.0);
    return vec2(
        distance(gun_muzzle(gun), vec3f(7.0, 3.0, -4.0)) < 1e-5,
        distance(gun_direction(gun), vec3f(1.0, 0.0, 0.0)) < 1e-5,
    );
}

// These guns should all fire within 2 s. A 10 m gap delays the next shot by 0.45 s,
// more than the random delay of up to 0.1 s. The forward gun should always fire first.
@expects(vec3(true))
fn test_a_broadside_runs_from_bow_to_stern() -> vec3<bool> {
    let ages = vec2f(2.0, 1000.0);
    let bow = gun_since_fired(1u, port_gun(15.0), ages);
    let middle = gun_since_fired(2u, port_gun(5.0), ages);
    let stern = gun_since_fired(3u, port_gun(-20.0), ages);
    return vec3(bow < 2.0 && bow > middle, middle > stern, stern > 0.0);
}

// Moving the gun to x = −5 puts it on the right (starboard) side. Only the left side
// has just received an order to fire.
@expects(vec2(true))
fn test_each_side_has_its_own_order() -> vec2<bool> {
    var starboard = port_gun(15.0);
    starboard.rows[0].w = -5.0;
    let ages = vec2f(0.0, 500.0);
    return vec2(gun_since_fired(1u, port_gun(15.0), ages) < 0.0, gun_since_fired(1u, starboard, ages) > 499.0);
}

// Sum the recoil through the first second after firing. The first step ends `early`
// seconds before the shot. Each step contributes force and torque multiplied by `dt`.
fn total_push(dt: f32, early: f32) -> vec2f {
    var push = vec2f(0.0);
    for (var since = -early; since < 1.0; since += dt) {
        let load = gun_kick(port_gun(-4.0), since, dt);
        push += dt * vec2f(load.force.x, load.torque.z);
    }
    return push;
}

// Firing along +x gives the ship an impulse of −26,000 N s along x. At a height of 3 m,
// the angular impulse about z is 7 × 0 − 3 × (−26,000) = 78,000 N m s.
// Both totals should stay the same as the step length and shot timing change.
@expects(vec3(true))
fn test_the_push_does_not_depend_on_the_step() -> vec3<bool> {
    let expected = vec2f(-26000.0, 78000.0);
    return vec3(
        all(abs(total_push(0.03, 0.01) - expected) < vec2f(1.0)),
        all(abs(total_push(0.008, 0.005) - expected) < vec2f(1.0)),
        all(abs(total_push(0.015625, 0.0) - expected) < vec2f(1.0)),
    );
}

// Check the gun before it fires, at full recoil (1.2 m after 1 s) and back in place after 5 s.
@expects(vec3f(0.0, 1.2, 0.0))
fn test_a_gun_rolls_back_and_out_again() -> vec3f {
    return vec3f(gun_slide(-1.0), gun_slide(1.0), gun_slide(5.0));
}

import demo::ship_guns::PartCopy;
import demo::ship_smoke::{Blast, blast_share, blast_time, gun_blast, is_ship_near_edge, is_smoky, smoke_corner};
import gale_physics::dynamics::rigid_body::{RigidPose_3d, RigidState_3d};

// In calm air the ship sits halfway across the 128 m by 128 m grid. Subtract 64 m from
// x and z to find the corner. The bottom stays 1.2 m below sea level.
@expects(vec3f(-54.0, -1.2, -44.0))
fn test_in_calm_air_the_ship_is_in_the_middle() -> vec3f {
    return smoke_corner(vec3f(10.0, 3.0, 20.0), vec2f(0.0));
}

// Wind along −x puts the centre at x = 10 − 22 = −12 m. The corner is another 64 m along −x.
@expects(vec3f(-76.0, -1.2, -44.0))
fn test_the_grid_reaches_further_downwind() -> vec3f {
    return smoke_corner(vec3f(10.0, 3.0, 20.0), vec2f(-8.0, 0.0));
}

// A quarter turn about y takes the barrel from +x to −z and the muzzle from (7, 3, 0)
// to (0, 3, −7) relative to the ship. Add the ship's position to get (100, 4, 43) m.
// At 3 m above the centre, a roll of 0.5 rad/s about z changes the x speed by −1.5 m/s.
// That leaves 4 − 1.5 = 2.5 m/s along x. The blast adds 60 m/s along −z.
@expects(vec3(true))
fn test_a_blast_follows_the_ship() -> vec3<bool> {
    let gun = PartCopy(mat3x4f(vec4f(0.0, 0.0, 2.0, 5.0), vec4f(0.0, 2.0, 0.0, 3.0), vec4f(-2.0, 0.0, 0.0, 0.0)), 0u);
    var hull = RigidState_3d();
    hull.pose = RigidPose_3d(vec3f(100.0, 1.0, 50.0), vec4f(0.0, 0.70710678, 0.0, 0.70710678));
    hull.velocity = vec3f(4.0, 0.0, 0.0);
    hull.spin = vec3f(0.0, 0.0, 0.5);
    let blast = gun_blast(4u, gun, hull, 0.1);
    return vec3(
        distance(blast.muzzle, vec3f(100.0, 4.0, 43.0)) < 1e-4,
        distance(blast.direction, vec3f(0.0, 0.0, -1.0)) < 1e-5,
        distance(blast.velocity, vec3f(2.5, 0.0, -60.0)) < 1e-4,
    );
}

// The nearest edge starts 64 − 22 = 42 m away. After 20 m of drift only 22 m remain,
// less than the 34 m needed around the ship.
@expects(vec2(false, true))
fn test_a_drifting_grid_leaves_the_ship_behind() -> vec2<bool> {
    let ship = vec3f(10.0, 3.0, 20.0);
    let corner = smoke_corner(ship, vec2f(39.0, 0.0));
    return vec2(is_ship_near_edge(ship, corner), is_ship_near_edge(ship, corner + vec3f(20.0, 0.0, 0.0)));
}

// Check full strength 2 m ahead of the muzzle and zero at the points behind and beside it.
// At `blast_time` even the point straight ahead should receive no more gas.
@expects(vec4f(1.0, 0.0, 0.0, 0.0))
fn test_a_blast_lies_in_front_of_the_muzzle() -> vec4f {
    let blast = Blast(vec3f(5.0, 3.0, 0.0), 0.0, vec3f(1.0, 0.0, 0.0), 2u, vec3f(60.0, 0.0, 0.0));
    var spent = blast;
    spent.since = blast_time;
    return vec4f(
        blast_share(blast, vec3f(7.0, 3.0, 0.0), 0.0),
        blast_share(blast, vec3f(2.5, 3.0, 0.0), 0.0),
        blast_share(blast, vec3f(7.0, 6.5, 0.0), 0.0),
        blast_share(spent, vec3f(7.0, 3.0, 0.0), 0.0),
    );
}

// Either a density of 0.0011 or a temperature 2 K above ambient is enough
// to keep the simulation running. A density of 0.0009 and a rise of 0.5 K
// fall below both limits. Fuel and oxygen use alone don't count.
@expects(array(true, true, false, false))
fn test_only_visible_smoke_or_heat_counts() -> array<bool, 4> {
    return array(
        is_smoky(vec4f(0.0011, 0.0, 0.0, 0.0)),
        is_smoky(vec4f(0.0, 2.0, 0.0, 0.0)),
        is_smoky(vec4f(0.0009, 0.5, 0.0, 0.0)),
        is_smoky(vec4f(0.0, 0.0, 1.0, 1.0)),
    );
}

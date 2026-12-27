//! Time a broadside and calculate its recoil. A broadside fires the cannons on one side of
//! the ship in quick succession, starting near the front (bow) and ending near the back (stern).
//!
//! In the barrel model, +z points along the barrel. The muzzle, where the shot leaves the gun,
//! is at (0, 0, 1). Use the barrel's `PartCopy` to locate it on the ship.

import gale_physics::dynamics::rigid_body::{RigidLoad_3d, rigid_force_at_3d};
import nibe_gpu::hash::float::hash_to_unit_f32;
import nibe_gpu::hash::integer::hash_combine;

/// One instance of a model part in the ship's `instances` buffer.
public struct PartCopy {
    /// Three rows of four values each. They scale, rotate and position the part on the ship.
    rows: mat3x4f,
    /// Index of the body that carries this part.
    body: u32,
}

/// Total number of cannons on both sides of the ship.
public const gun_count = 54u;
/// First barrel index in `instances`. All `gun_count` barrels occupy consecutive entries.
public const first_barrel = 308u;
/// First carriage index in `instances`. Carriages follow the same order as barrels.
public const first_carriage = 254u;

/// Use this many seconds for a side that has never fired. Its guns start ready to fire.
public const long_ago = 1000.0;

/// Time in seconds after an order by which the last gun has finished releasing gas.
public const broadside_time = 3.0;

// Recoil impulse per shot in N s. The demo uses four times the estimate of 6,500 N s
// to make the ship's roll easier to see.
const shot_push = 26000.0;

// Delay in seconds per metre towards the stern, then maximum extra delay in seconds.
const ripple = 0.045;
const hesitation = 0.1;

// Recoil distance in metres. Times in seconds give the duration of recoil, the time from
// the shot until the gun starts moving forwards, and the duration of that return.
const slide_length = 1.2;
const slide_back = 0.25;
const reload = 2.5;
const run_out = 2.0;

/// Returns the muzzle position in metres in ship coordinates, before recoil.
@must_use
public fn gun_muzzle(barrel: PartCopy) -> vec3f {
    return vec4f(0.0, 0.0, 1.0, 1.0) * barrel.rows;
}

/// Returns the firing direction as a unit vector in ship coordinates. Pass the barrel or carriage.
@must_use
public fn gun_direction(part: PartCopy) -> vec3f {
    return normalize(vec4f(0.0, 0.0, 1.0, 0.0) * part.rows);
}

/// Returns seconds since the shot. A result of −0.2 means the gun will fire in 0.2 s.
///
/// Pass the gun index from 0 to `gun_count - 1` and its barrel or carriage. As in `OceanScene`,
/// `ages` gives seconds since each side's last order, left (port, +x) first and right (starboard)
/// second. Use `long_ago` for a side that has never fired.
@must_use
public fn gun_since_fired(gun: u32, part: PartCopy, ages: vec2f) -> f32 {
    let place = vec4f(0.0, 0.0, 0.0, 1.0) * part.rows;
    let age = select(ages.y, ages.x, place.x > 0.0);
    return age - ripple * (17.0 - place.z) - hesitation * hash_to_unit_f32(hash_combine(gun, 5u));
}

/// Returns how far the gun has moved back along the barrel in metres, from 0 to 1.2.
/// Pass `gun_since_fired` in seconds. The distance is zero before firing and after the return.
@must_use
public fn gun_slide(since: f32) -> f32 {
    let back = saturate(since / slide_back);

    // The ropes slow the gun to a stop. After reloading, the crew rolls it forwards again.
    let out = smoothstep(0.0, 1.0, (since - reload) / run_out);
    return slide_length * back * (2.0 - back) * (1.0 - out);
}

/// Returns the average recoil force in N and torque in N m over the step, in ship coordinates.
/// Pass the step length `dt` in seconds and `since` from `gun_since_fired` at the end of the step.
///
/// Only a shot with `0 <= since < dt` contributes. It gives the ship the same impulse for any
/// positive step length. All other shots return zero force and torque.
@must_use
public fn gun_kick(barrel: PartCopy, since: f32, dt: f32) -> RigidLoad_3d {
    if since < 0.0 || since >= dt {
        return RigidLoad_3d();
    }
    return rigid_force_at_3d(gun_muzzle(barrel), -shot_push / dt * gun_direction(barrel));
}

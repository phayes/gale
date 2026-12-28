import gale_gpu::collision::solid::{Solid_3d, solid_disturbs_3d};
import gale_gpu::dynamics::rest::{rest_asleep, rest_awake, rest_phase, rest_settling};

// With a patience of 5, a group that moved in step 100 is awake up to step 105, settles in steps
// 106 to 109 and sleeps from step 110.
@expects(vec4u(0u, 1u, 1u, 2u))
fn test_phases() -> vec4u {
    return vec4u(
        rest_phase(105u, 100u, 5u),
        rest_phase(106u, 100u, 5u),
        rest_phase(109u, 100u, 5u),
        rest_phase(110u, 100u, 5u),
    );
}

// Moving in this very step counts as awake. No patience turns rest off. Counting past the end of
// `u32` changes nothing: step 3 comes 10 steps after 2^32 - 7.
@expects(vec4u(0u, 0u, 2u, 1u))
fn test_special_steps() -> vec4u {
    return vec4u(
        rest_phase(100u, 100u, 5u),
        rest_phase(100000u, 100u, 0u),
        rest_phase(3u, 0xfffffff9u, 5u),
        rest_phase(2u, 0xfffffff9u, 5u),
    );
}

// Follow one wheel for 100 steps of a second. It starts at a speed of 1 and halves it in every
// awake step. Return the first step in which it sleeps, its speed then, the first later step in
// which it wakes and the first step in which it sleeps again.
fn follow_wheel(ball_speed: f32) -> vec4f {
    var speed = 1.0;
    var last_moved = 0u;
    var result = vec4f(-1.0);
    for (var step = 0u; step < 100u; step++) {
        // From step 12, a ball of radius 1 approaches from x = 20. It passes the wheel at the
        // origin and moves on.
        let x = 20.0 - ball_speed * f32(step - min(step, 12u));
        let ball = Solid_3d(
            vec3f(x, 0.0, 0.0), 1.0, vec4f(0.0, 0.0, 0.0, 1.0), vec3f(0.0), vec3f(-ball_speed, 0.0, 0.0), vec3f(0.0),
        );
        if solid_disturbs_3d(ball, 1.0, vec3f(0.0), 3.0, 0.01) {
            last_moved = step;
        }

        let phase = rest_phase(step, last_moved, 5u);
        if phase == rest_awake {
            speed *= 0.5;
            if speed > 0.1 {
                last_moved = step;
            }
            if result.x >= 0.0 && result.z < 0.0 {
                result.z = f32(step);
            }
        } else if phase == rest_settling {
            speed = 0.0;
        } else if result.x < 0.0 {
            result.x = f32(step);
            result.y = speed;
        } else if result.z >= 0.0 && result.w < 0.0 {
            result.w = f32(step);
        }
    }
    return result;
}

// The speed is still 0.125 after step 2 and 0.0625 after step 3, so the wheel last moves in step
// 2 and sleeps ten steps later. Halfway through step k the ball is at x = 32.5 - k. It can come
// within 3 when that is at most 3 + 1 + 0.5 away: from step 28 to step 37. The wheel then sleeps
// again ten steps after the ball has left.
@expects(vec4f(12.0, 0.0, 28.0, 47.0))
fn test_ball_wakes_wheel_until_it_has_left() -> vec4f {
    return follow_wheel(1.0);
}

// A ball that doesn't move never wakes it.
@expects(vec4f(12.0, 0.0, -1.0, -1.0))
fn test_stays_asleep() -> vec4f {
    return follow_wheel(0.0);
}

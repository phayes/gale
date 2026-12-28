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

// Movement in the current step or zero patience keeps the group awake. Across the `u32` wrap, step
// 3 is 10 steps after 2^32 - 7.
@expects(vec4u(0u, 0u, 2u, 1u))
fn test_special_steps() -> vec4u {
    return vec4u(
        rest_phase(100u, 100u, 5u),
        rest_phase(100000u, 100u, 0u),
        rest_phase(3u, 0xfffffff9u, 5u),
        rest_phase(2u, 0xfffffff9u, 5u),
    );
}

// Track the wheel for 100 one-second steps. Its speed starts at 1 and halves each awake step.
// Record when it first sleeps, its speed then, when it wakes and when it sleeps again.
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

// Speed drops from 0.125 to 0.0625 between steps 2 and 3, crossing the 0.1 threshold. The wheel
// sleeps at step 2 + 5 + 4 + 1 = 12. At the midpoint of step k the ball is at x = 32.5 - k.
// Allowing for its radius and half a step of travel gives |x| <= 3 + 1 + 0.5 for steps 28 through
// 37. The wheel sleeps again at step 37 + 10 = 47.
@expects(vec4f(12.0, 0.0, 28.0, 47.0))
fn test_ball_wakes_wheel_until_it_has_left() -> vec4f {
    return follow_wheel(1.0);
}

// A ball that doesn't move never wakes it.
@expects(vec4f(12.0, 0.0, -1.0, -1.0))
fn test_stays_asleep() -> vec4f {
    return follow_wheel(0.0);
}

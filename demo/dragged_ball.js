// Drag the ball through smoke or fire. When left alone, it moves on its own.

import { limit } from './common.js';
import { STEP } from './gas_grid.js';
import { add, dot, pointerRay } from './volume_view.js';

// Wait this many seconds after release before the ball starts wandering again.
const REST = 2;

// Create a ball that follows the pointer at the depth where you grab it. Call
// `createBall` before `orbit` so dragging the ball moves it and dragging elsewhere turns
// the camera.
//
// Have `camera` return the current view from `aim`. Return true from `isShown` to allow
// dragging. Give `size` in metres. The grid is centred at x = 0 and z = 0. Set the speed
// limit `fastest` in metres per second. Use `wander(time)` to choose a target when the
// ball moves on its own.
export function createBall(canvas, { camera, isShown, position, radius, fastest, size, wander }) {
  let held = null;
  let target = position;
  let idleSeconds = Infinity;
  const ball = {
    position,
    velocity: [0, 0, 0],

    // Advance the ball one step. Give the current simulation time in seconds.
    move(time) {
      idleSeconds += STEP;
      if (!held && idleSeconds > REST) target = wander(time);

      // Keep the target far enough from the ground and grid edges for the whole ball to
      // fit.
      const room = 0.15 + radius;
      const [width, height, depth] = size;
      const goal = [
        limit(target[0], room - width / 2, width / 2 - room),
        limit(target[1], radius + 0.01, height - 2 * room),
        limit(target[2], room - depth / 2, depth / 2 - room),
      ];

      // Cap the speed and ease into turns by blending the old and new velocities.
      let wanted = add(goal, ball.position, -1).map((gap) => 10 * gap);
      const speed = Math.hypot(...wanted);
      if (speed > fastest) wanted = wanted.map((value) => (value * fastest) / speed);
      ball.velocity = add(ball.velocity.map((value) => 0.75 * value), wanted, 0.25);
      ball.position = add(ball.position, ball.velocity, STEP);
    },
  };

  canvas.addEventListener('pointerdown', (event) => {
    const view = camera();
    const ray = pointerRay(canvas, view, event);
    const offset = add(ball.position, view.eye, -1);
    const nearest = dot(offset, ray) / dot(ray, ray);
    const gap = Math.hypot(...add(offset, ray, -nearest));
    if (!isShown() || nearest <= 0 || gap > 1.3 * radius) return;
    event.stopImmediatePropagation();
    canvas.setPointerCapture(event.pointerId);
    held = { pointer: event.pointerId, depth: dot(offset, view.forward) };
    target = ball.position;
  });
  canvas.addEventListener('pointermove', (event) => {
    if (held?.pointer !== event.pointerId) return;
    event.stopImmediatePropagation();
    const view = camera();
    target = add(view.eye, pointerRay(canvas, view, event), held.depth);
  });
  for (const name of ['pointerup', 'pointercancel']) {
    canvas.addEventListener(name, (event) => {
      if (held?.pointer !== event.pointerId) return;
      held = null;
      idleSeconds = 0;
    });
  }
  return ball;
}

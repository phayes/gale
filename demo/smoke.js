// Run the interactive smoke demo. Before serving `demo/`, run `cargo run --example link_demo`
// from the repository root to build the WebGPU shaders.

import { GpuTimer, limit, loadShader, openDevice, orbit, runFrames, showFailure } from './common.js';
import { MOST_STEPS, STEP, createCurls, flowReport } from './gas_grid.js';
import { BOX_SHADERS, VIEW_BYTES, createSmokeBox } from './smoke_box.js';
import { add, aim, createPainter, dot, pointerRay, stepCounter } from './volume_view.js';

const canvas = document.querySelector('#view');
const controls = document.querySelector('#controls');

// At 16 cells per metre the grid spans 4 m × 6 m × 4 m, including the outside air.
const CELLS = [64, 96, 64];
const SPACING = 1 / 16;
const BALL_RADIUS = 0.35;
const FASTEST_BALL = 4;
const LOOK_AT = [0, 2.5, 0];

// Match `detail_width` in `smoke_draw.wesl` so the curls repeat without a jump.
// Measure the pattern width in metres and its upward speed in metres per second.
const DETAIL_WIDTH = 1.6;
const DETAIL_SPEED = 1.5;

async function main() {
  const { device, timed, isLost } = await openDevice();
  const viewBuffer = device.createBuffer({ label: 'view', size: VIEW_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const [draw, bake, ...shaders] = await Promise.all(['smoke_draw', 'bake_curls', ...BOX_SHADERS].map((name) => loadShader(device, name)));
  const [box, { curls, repeating }] = await Promise.all([
    createSmokeBox(device, shaders, viewBuffer, { cells: CELLS, spacing: SPACING }),
    createCurls(device, bake),
  ]);
  const painter = await createPainter(device, canvas, draw, [viewBuffer, box.smooth, box.gas, box.light, curls, repeating]);

  const timer = timed ? new GpuTimer(device) : null;
  controls.addEventListener('submit', (event) => event.preventDefault());
  controls.addEventListener('change', () => timer?.reset());
  const showValues = () => {
    controls.speed.value = `${Number(controls.wind.value).toFixed(1)} m/s`;
    controls.heating.value = `${controls.heat.value} K`;
    controls.eddies.value = controls.swirl.value;
    controls.curls.value = Number(controls.detail.value).toFixed(1);
  };
  controls.addEventListener('input', showValues);
  showValues();

  const look = { yaw: 0.35, pitch: 0.06, distance: 8.5 };
  const camera = () => aim(canvas, look, LOOK_AT, () => 0.2);

  // Keep the ball at its original depth while dragging. Handle ball drags before `orbit`
  // so dragging elsewhere still rotates the camera.
  const ball = { position: [1.4, 1.6, 0], velocity: [0, 0, 0], held: null, target: null, idleSeconds: Infinity };
  canvas.addEventListener('pointerdown', (event) => {
    const view = camera();
    const ray = pointerRay(canvas, view, event);
    const offset = add(ball.position, view.eye, -1);
    const nearest = dot(offset, ray) / dot(ray, ray);
    const gap = Math.hypot(...add(offset, ray, -nearest));
    if (!controls.ball.checked || nearest <= 0 || gap > 1.3 * BALL_RADIUS) return;
    event.stopImmediatePropagation();
    canvas.setPointerCapture(event.pointerId);
    ball.held = { pointer: event.pointerId, depth: dot(offset, view.forward) };
    ball.target = ball.position;
  });
  canvas.addEventListener('pointermove', (event) => {
    if (ball.held?.pointer !== event.pointerId) return;
    event.stopImmediatePropagation();
    const view = camera();
    ball.target = add(view.eye, pointerRay(canvas, view, event), ball.held.depth);
  });
  for (const name of ['pointerup', 'pointercancel']) {
    canvas.addEventListener(name, (event) => {
      if (ball.held?.pointer !== event.pointerId) return;
      ball.held = null;
      ball.idleSeconds = 0;
    });
  }
  orbit(canvas, look, { nearest: 3, furthest: 20, lowest: -0.2 });

  // Follow the drag target. Two seconds after release, resume sweeping through the plume.
  let time = 0;
  function moveBall() {
    ball.idleSeconds += STEP;
    if (!ball.held && ball.idleSeconds > 2) {
      ball.target = [1.45 * Math.cos(0.9 * time), 1.7 + 0.5 * Math.sin(0.37 * time), 0.35 * Math.sin(0.61 * time)];
    }

    // Leave room for the ball's radius when limiting the target near the ground and grid edges.
    const room = 0.15 + BALL_RADIUS;
    const [width, height, depth] = box.size;
    const goal = [
      limit(ball.target[0], room - width / 2, width / 2 - room),
      limit(ball.target[1], BALL_RADIUS + 0.01, height - 2 * room),
      limit(ball.target[2], room - depth / 2, depth / 2 - room),
    ];

    // Limit speed in metres per second and smooth changes in direction.
    let wanted = add(goal, ball.position, -1).map((gap) => 10 * gap);
    const speed = Math.hypot(...wanted);
    if (speed > FASTEST_BALL) wanted = wanted.map((value) => (value * FASTEST_BALL) / speed);
    ball.velocity = add(ball.velocity.map((value) => 0.75 * value), wanted, 0.25);
    ball.position = add(ball.position, ball.velocity, STEP);
  }

  function writeStep(index) {
    time += STEP;
    moveBall();
    const wind = Number(controls.wind.value);
    box.writeStep(index, {
      ball: ball.position,
      ballRadius: controls.ball.checked ? BALL_RADIUS : 0,
      ballVelocity: ball.velocity,
      wind: [0.96 * wind, 0, 0.28 * wind],
      time,
      source: [0, 0.25, 0],
      sourceRadius: 0.32,
      smoke: 1,
      heating: Number(controls.heat.value),
      material: { ambient: 290, gravity: 9.8, weight: 0.2, swirl: Number(controls.swirl.value), fade: 0.12, cooling: 0.35 },
    });
  }

  function writeView() {
    const { eye, right, up, forward, pixel } = camera();
    device.queue.writeBuffer(viewBuffer, 0, new Float32Array([
      ...eye, pixel,
      ...right, Number(controls.detail.value),
      ...up, (DETAIL_SPEED * time) % DETAIL_WIDTH,
      ...forward, box.spacing,
      ...box.origin, controls.ball.checked ? BALL_RADIUS : 0,
      ...ball.position, 10,
    ]));
  }

  const countSteps = stepCounter(STEP, MOST_STEPS);
  const report = flowReport(device, box);
  function drawFrame(dt) {
    painter.fitCanvas();
    const steps = countSteps(dt);
    for (let i = 0; i < steps; i++) writeStep(i);
    writeView();

    const encoder = device.createCommandEncoder();
    const clock = steps > 0 ? timer : null;
    const physics = encoder.beginComputePass({ timestampWrites: clock?.writes(0) });
    for (let i = 0; i < steps; i++) box.step(physics, i);
    box.shade(physics);
    physics.end();
    const showReport = steps > 0 ? report(encoder) : null;
    painter.draw(encoder, clock);

    clock?.resolve(encoder);
    device.queue.submit([encoder.finish()]);
    clock?.collect();
    showReport?.().catch(showFailure);
  }
  runFrames({ canvas, device, isLost, timer, longestStep: MOST_STEPS * STEP, draw: drawFrame });
}

main().catch(showFailure);

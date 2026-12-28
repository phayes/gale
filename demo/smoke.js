// Run the interactive smoke demo. Before serving `demo/`, run `cargo run --example link_demo`
// from the repository root to build the WebGPU shaders.

import { GpuTimer, loadShader, openDevice, orbit, runFrames, showFailure } from './common.js';
import { createBall } from './dragged_ball.js';
import { MOST_STEPS, STEP, createCurls, flowReport } from './gas_grid.js';
import { BOX_SHADERS, VIEW_BYTES, createSmokeBox } from './smoke_box.js';
import { aim, createPainter, stepCounter } from './volume_view.js';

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
  const painter = await createPainter(device, canvas, draw, [viewBuffer, box.smooth, box.gas, box.light, curls, repeating, box.cover]);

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

  // The ball moves through the rising smoke on its own until you grab it. Release it to
  // let it resume after a pause.
  const ball = createBall(canvas, {
    camera,
    isShown: () => controls.ball.checked,
    position: [1.4, 1.6, 0],
    radius: BALL_RADIUS,
    fastest: FASTEST_BALL,
    size: box.size,
    wander: (time) => [1.45 * Math.cos(0.9 * time), 1.7 + 0.5 * Math.sin(0.37 * time), 0.35 * Math.sin(0.61 * time)],
  });
  orbit(canvas, look, { nearest: 3, furthest: 20, lowest: -0.2 });

  let time = 0;
  function writeStep(index) {
    time += STEP;
    ball.move(time);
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
    box.shade(physics, Number(controls.detail.value));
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

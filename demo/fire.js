// Build the WebGPU shaders with `cargo run --example link_demo` from the repository
// root. Then serve `demo/` to run the interactive fire demo.

import { GpuTimer, loadShader, openDevice, orbit, runFrames, showFailure } from './common.js';
import { createBall } from './dragged_ball.js';
import { FIRE_SHADERS, createFireBox } from './fire_box.js';
import { MOST_STEPS, STEP, createCurls, flowReport } from './gas_grid.js';
import { VIEW_BYTES } from './smoke_box.js';
import { aim, createPainter, stepCounter } from './volume_view.js';

const canvas = document.querySelector('#view');
const controls = document.querySelector('#controls');

// Each cell is 0.18 m wide. Including the outside air, the grid covers about 11.5 m ×
// 17.3 m × 11.5 m.
const CELLS = [64, 96, 64];
const SPACING = 0.18;
const BALL_RADIUS = 0.7;
const FASTEST_BALL = 6;
const LOOK_AT = [0, 6, 0];

// Set the curl pattern's width in metres and its rise speed in metres per second. Match
// the width to `detail_width` in `fire_draw.wesl` so the pattern repeats smoothly.
const DETAIL_WIDTH = 3.2;
const DETAIL_SPEED = 4;

// Set the fireball's radius and the height of its centre in metres. Feed it for
// `PUFF_SECONDS` seconds so the first rush of expanding gas doesn't blow all the fuel
// away.
const PUFF_RADIUS = 1.6;
const PUFF_HEIGHT = 1.8;
const PUFF_SECONDS = 0.25;

// New fuel starts mixed with air at 285 + 450 = 735 K, just above the 700 K ignition
// point. As the first part burns, the gas expands to twice its volume. The rest burns
// more slowly as fresh air mixes in.
const HEATING = 450;
const USED_AIR = 0.2;
const FIRE = { ignition: 700, burnRate: 8, heat: 1900, soot: 2.5, cooling: 0.08 };

// The simulation gives hot gas the same weight as cold air, so it rises too slowly.
// Raising gravity above Earth's 9.8 m/s² helps the flames rise faster.
const AIR = { ambient: 285, gravity: 16, weight: 0, fade: 0.15, cooling: 0 };

async function main() {
  const { device, timed, isLost } = await openDevice();
  const viewBuffer = device.createBuffer({ label: 'view', size: VIEW_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const [draw, bake, ...shaders] = await Promise.all(['fire_draw', 'bake_curls', ...FIRE_SHADERS].map((name) => loadShader(device, name)));
  const [box, { curls, repeating }] = await Promise.all([
    createFireBox(device, shaders, viewBuffer, { cells: CELLS, spacing: SPACING }),
    createCurls(device, bake),
  ]);
  const painter = await createPainter(device, canvas, draw, [viewBuffer, box.smooth, box.gas, box.light, curls, repeating, box.cover], [box.lamps, box.groundLight]);

  const timer = timed ? new GpuTimer(device) : null;
  controls.addEventListener('submit', (event) => event.preventDefault());
  controls.addEventListener('change', () => timer?.reset());
  const showValues = () => {
    controls.speed.value = `${Number(controls.wind.value).toFixed(1)} m/s`;
    controls.size.value = `${Number(controls.pool.value).toFixed(1)} m`;
    controls.richness.value = Number(controls.fuel.value).toFixed(1);
    controls.eddies.value = controls.swirl.value;
    controls.curls.value = Number(controls.detail.value).toFixed(1);
  };
  controls.addEventListener('input', showValues);
  showValues();

  let time = 0;
  let puffEnd = 0;
  controls.burst.addEventListener('click', () => { puffEnd = time + PUFF_SECONDS; });

  const look = { yaw: 0.35, pitch: 0.02, distance: 20 };
  const camera = () => aim(canvas, look, LOOK_AT, () => 0.4);
  const ball = createBall(canvas, {
    camera,
    isShown: () => controls.ball.checked,
    position: [3, 2, 0],
    radius: BALL_RADIUS,
    fastest: FASTEST_BALL,
    size: box.size,
    wander: (now) => [3.8 * Math.cos(0.5 * now), 2.8 + 1.4 * Math.sin(0.23 * now), 0.8 * Math.sin(0.41 * now)],
  });
  orbit(canvas, look, { nearest: 7, furthest: 45, lowest: -0.2 });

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
      source: [0, 0.1, 0],
      sourceRadius: Number(controls.pool.value),
      heating: HEATING,
      material: { ...AIR, swirl: Number(controls.swirl.value) },
      puff: [0, PUFF_HEIGHT, 0],
      puffRadius: time < puffEnd ? PUFF_RADIUS : 0,
      fuel: Number(controls.fuel.value),
      usedAir: USED_AIR,
      fire: FIRE,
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
      ...ball.position, 5,
    ]));
  }

  const countSteps = stepCounter(STEP, MOST_STEPS);
  const report = flowReport(device, box);
  function drawFrame(dt) {
    painter.fitCanvas();
    const steps = countSteps(dt);
    for (let i = 0; i < steps; i++) writeStep(i);
    writeView();

    // A fireball swells quickly, so balance the flow more carefully until a second after it.
    box.setPairs(time < puffEnd + 1 ? 2 : 1);

    const encoder = device.createCommandEncoder();
    const clock = steps > 0 ? timer : null;
    const physics = encoder.beginComputePass({ timestampWrites: clock?.writes(0) });
    for (let i = 0; i < steps; i++) box.step(physics, i);
    if (steps > 0) box.shade(physics, Number(controls.detail.value));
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

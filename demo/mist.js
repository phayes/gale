// Run the interactive demo of a walker moving through ground mist. Build the WebGPU
// shaders with `cargo run --example link_demo` from the repository root before serving
// `demo/`.

import { GpuTimer, loadShader, openDevice, orbit, runFrames, showFailure } from './common.js';
import { MOST_STEPS, STEP, createCurls, flowReport } from './gas_grid.js';
import { VIEW_BYTES, WINDOW_SHADERS, createMistWindow, layerFloats } from './mist_window.js';
import { add, aim, createPainter, dot, pointerRay, stepCounter } from './volume_view.js';

const canvas = document.querySelector('#view');
const controls = document.querySelector('#controls');

// At 8 cells per metre, the grid covers 16 m × 2 m × 16 m including outside air.
const CELLS = [128, 16, 128];
const SPACING = 1 / 8;
const WALKER_RADIUS = 0.35;
const WALKER_HEIGHT = 1.75;
const FASTEST_WALK = 4;

// Match the terrain height in metres from `ground_at` in `mist_scene.wesl` so the walker
// stays on the surface.
const groundHeight = (x, z) => 0.22 * Math.sin(0.23 * x + 0.5) * Math.cos(0.19 * z) + 0.1 * Math.sin(0.41 * x - 0.37 * z);

// Return the walker's target after `time` seconds. The path crosses itself so the walker
// can pass through an earlier wake.
const pathAt = (time) => [11 * Math.sin(0.2 * time), 0, 7 * Math.sin(0.3 * time)];

async function main() {
  const { device, timed, isLost } = await openDevice();
  const viewBuffer = device.createBuffer({ label: 'view', size: VIEW_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const [draw, bake, ...shaders] = await Promise.all(['mist_draw', 'bake_curls', ...WINDOW_SHADERS].map((name) => loadShader(device, name)));
  const [grid, { curls, repeating }] = await Promise.all([
    createMistWindow(device, shaders, viewBuffer, { cells: CELLS, spacing: SPACING }),
    createCurls(device, bake),
  ]);
  const painter = await createPainter(device, canvas, draw, [viewBuffer, grid.smooth, grid.gas, curls, repeating, grid.light]);

  const timer = timed ? new GpuTimer(device) : null;
  controls.addEventListener('submit', (event) => event.preventDefault());
  controls.addEventListener('change', () => timer?.reset());
  const value = (name) => Number(controls[name].value);
  const showValues = () => {
    controls.speed.value = `${value('wind').toFixed(1)} m/s`;
    controls.metres.value = `${value('depth').toFixed(2)} m`;
    controls.haze.value = value('thickness').toFixed(1);
    controls.rate.value = `${value('refill').toFixed(2)} /s`;
    controls.curls.value = value('detail').toFixed(1);
  };
  controls.addEventListener('input', showValues);
  controls.depth.addEventListener('input', () => grid.restart());
  const isSharp = (name) => controls.sharp.value.includes(name);
  const setSharpness = () => grid.setSharpness({ air: isSharp('air'), gas: isSharp('gas') });
  controls.sharp.addEventListener('change', setSharpness);
  setSharpness();
  showValues();
  const layer = () => ({ density: 1, depth: value('depth'), patchiness: 0.3, patchSize: 3, refill: value('refill') });

  // Follow the walker with a camera at least 0.15 m above the local ground.
  const walker = { feet: pathAt(0), velocity: [0, 0, 0], held: null, target: null, idleSeconds: Infinity };
  walker.feet[1] = groundHeight(walker.feet[0], walker.feet[2]);
  const look = { yaw: 0.62, pitch: 0.42, distance: 9 };
  const camera = () => aim(canvas, look, add(walker.feet, [0, 0.8, 0]), ([x, , z]) => groundHeight(x, z) + 0.15);

  // Handle drags on the walker before `orbit` sees them. Dragging elsewhere rotates the
  // view.
  const groundUnder = (event) => {
    const view = camera();
    const ray = pointerRay(canvas, view, event);
    const depth = (walker.feet[1] - view.eye[1]) / Math.min(ray[1], -0.02);
    return add(view.eye, ray, Math.min(depth, 25));
  };
  canvas.addEventListener('pointerdown', (event) => {
    const view = camera();
    const ray = pointerRay(canvas, view, event);
    const middle = add(walker.feet, [0, WALKER_HEIGHT / 2, 0]);
    const offset = add(middle, view.eye, -1);
    const [across, height, depth] = add(offset, ray, -dot(offset, view.forward));
    if (Math.hypot(across, depth) > 1.5 * WALKER_RADIUS || Math.abs(height) > 0.6 * WALKER_HEIGHT) return;
    event.stopImmediatePropagation();
    canvas.setPointerCapture(event.pointerId);
    walker.held = event.pointerId;
    walker.target = walker.feet;
  });
  canvas.addEventListener('pointermove', (event) => {
    if (walker.held !== event.pointerId) return;
    event.stopImmediatePropagation();
    walker.target = groundUnder(event);
  });
  for (const name of ['pointerup', 'pointercancel']) {
    canvas.addEventListener(name, (event) => {
      if (walker.held !== event.pointerId) return;
      walker.held = null;
      walker.idleSeconds = 0;
    });
  }
  orbit(canvas, look, { nearest: 3, furthest: 20, lowest: -0.05 });

  // Steer towards the pointer while dragging. Resume following the path two seconds
  // after release.
  let pathTime = 0;
  function moveWalker() {
    walker.idleSeconds += STEP;
    if (walker.held === null && walker.idleSeconds > 2) {
      pathTime += STEP;
      walker.target = pathAt(pathTime);
    }
    const before = walker.feet;
    const [x, , z] = add(walker.target ?? before, before, -1);
    const scale = Math.min(4, FASTEST_WALK / Math.max(Math.hypot(x, z), 1e-6));
    const speed = [0, 2].map((axis, i) => 0.85 * walker.velocity[axis] + 0.15 * scale * [x, z][i]);

    // Adjust foot height to the terrain so the velocity includes uphill and downhill
    // motion.
    const next = [before[0] + speed[0] * STEP, 0, before[2] + speed[1] * STEP];
    next[1] = groundHeight(next[0], next[2]);
    walker.velocity = add(next, before, -1).map((moved) => moved / STEP);
    walker.feet = next;
  }

  let drift = [0, 0];
  function writeStep(index) {
    moveWalker();
    const wind = [0.9 * value('wind'), 0, 0.44 * value('wind')];
    drift = [drift[0] + wind[0] * STEP, drift[1] + wind[2] * STEP];
    grid.writeStep(index, {
      feet: walker.feet,
      ground: walker.feet[1],
      walkerRadius: WALKER_RADIUS,
      walkerHeight: WALKER_HEIGHT,
      walkerVelocity: walker.velocity,
      wind,
      drift,

      // Sharpening helps curls last longer. Reduce the extra swirl so small
      // ripples don't grow into visible noise.
      material: { ambient: 290, gravity: 9.8, weight: 0.3, swirl: isSharp('air') ? 0.5 : 2, fade: 0, cooling: 0 },
      layer: layer(),
    });
  }

  // Padding at float index 27 aligns `layer` at byte 112 in `MistView`.
  const data = new ArrayBuffer(VIEW_BYTES);
  const [floats, integers] = [new Float32Array(data), new Int32Array(data)];
  function writeView() {
    const { eye, right, up, forward, pixel } = camera();
    floats.set([...eye, pixel, ...right, value('detail'), ...up, value('thickness'), ...forward, SPACING], 0);
    integers.set(grid.corner, 16);
    floats.set([Number(controls.edge.checked), ...walker.feet, WALKER_RADIUS, ...drift, WALKER_HEIGHT], 19);
    floats.set(layerFloats(layer()), 28);
    device.queue.writeBuffer(viewBuffer, 0, data);
  }

  const countSteps = stepCounter(STEP, MOST_STEPS);
  const report = flowReport(device, grid);
  function drawFrame(dt) {
    painter.fitCanvas();
    const steps = countSteps(dt);
    for (let i = 0; i < steps; i++) writeStep(i);
    if (grid.corner) writeView();

    const encoder = device.createCommandEncoder();
    const clock = steps > 0 ? timer : null;
    const physics = encoder.beginComputePass({ timestampWrites: clock?.writes(0) });
    for (let i = 0; i < steps; i++) grid.step(physics, i);
    grid.shade(physics);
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

// Run the interactive smoke demo. Before serving `demo/`, run `cargo run --example link_demo`
// from the repository root to build the WebGPU shaders.

import { GpuTimer, limit, loadShader, openDevice, orbit, runFrames, showFailure } from './common.js';
import { bindGroup } from './sea.js';
import { MOST_STEPS, OutflowReader, STEP, VIEW_BYTES, createSmokeBox } from './smoke_box.js';

const canvas = document.querySelector('#view');
const controls = document.querySelector('#controls');

// At 16 cells per metre the grid spans 4 m × 6 m × 4 m, including the outside air.
const CELLS = [64, 96, 64];
const SPACING = 1 / 16;
const BALL_RADIUS = 0.35;
const FASTEST_BALL = 4;
const LOOK_AT = [0, 2.5, 0];
const FIELD_OF_VIEW = 0.75;

// Match `detail_width` in `smoke_draw.wesl` so the curls repeat without a jump.
// Measure the pattern width in metres and its upward speed in metres per second.
const DETAIL_WIDTH = 1.6;
const DETAIL_SPEED = 1.5;

const add = (a, b, scale = 1) => a.map((value, i) => value + scale * b[i]);
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

async function main() {
  const { device, timed, isLost } = await openDevice();
  const context = canvas.getContext('webgpu');
  const format = navigator.gpu.getPreferredCanvasFormat();
  const linearFormat = `${format}-srgb`;
  context.configure({ device, format, viewFormats: [linearFormat], alphaMode: 'opaque' });

  const viewBuffer = device.createBuffer({ label: 'view', size: VIEW_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const [draw, ...shaders] = await Promise.all(['smoke_draw', 'smoke_step', 'smoke_light'].map((name) => loadShader(device, name)));
  const box = await createSmokeBox(device, shaders, viewBuffer, { cells: CELLS, spacing: SPACING });
  const render = (fragment, formats) => device.createRenderPipelineAsync({
    label: fragment,
    layout: 'auto',
    vertex: { module: draw, entryPoint: 'screen_vertex' },
    fragment: { module: draw, entryPoint: fragment, targets: formats.map((one) => ({ format: one })) },
  });
  const [march, paint] = await Promise.all([render('march', ['rgba16float', 'r32float']), render('paint', [linearFormat])]);
  const shared = [viewBuffer, box.smooth, box.gas, box.light, box.detail, box.repeating];
  const marchGroup = bindGroup(device, march.getBindGroupLayout(0), shared);

  // Resize the canvas and both smoke textures together. Round half sizes up to include
  // the last row or column when the canvas has an odd dimension.
  let targets;
  function fitCanvas() {
    const largest = Math.max(canvas.clientWidth, canvas.clientHeight, 1);
    const scale = Math.min(devicePixelRatio, 2, device.limits.maxTextureDimension2D / largest);
    const [width, height] = [canvas.clientWidth, canvas.clientHeight].map((n) => Math.max(1, Math.floor(n * scale)));
    if (targets && canvas.width === width && canvas.height === height) return targets;
    canvas.width = width;
    canvas.height = height;
    targets?.textures.forEach((texture) => texture.destroy());
    const textures = ['rgba16float', 'r32float'].map((one) => device.createTexture({
      label: 'smoke',
      size: [Math.ceil(width / 2), Math.ceil(height / 2)],
      format: one,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    }));
    const views = textures.map((texture) => texture.createView());
    targets = { textures, views, group: bindGroup(device, paint.getBindGroupLayout(0), [...shared, ...views]) };
    return targets;
  }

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

  // Set the camera position and the vectors from the image centre to its right and top
  // edges on a plane one metre ahead.
  const look = { yaw: 0.35, pitch: 0.06, distance: 8.5 };
  function camera() {
    const [across, level, rise] = [Math.sin(look.yaw), Math.cos(look.yaw), Math.sin(look.pitch)];
    const flat = Math.cos(look.pitch);
    const away = [across * flat, rise, level * flat];
    const eye = add(LOOK_AT, away, look.distance);
    eye[1] = Math.max(eye[1], 0.2);
    const forward = away.map((value) => -value);
    const right = [level, 0, -across];
    const up = [-across * rise, flat, -level * rise];
    const half = Math.tan(FIELD_OF_VIEW / 2);
    const scaled = (vector, by) => vector.map((value) => value * by);
    return { eye, forward, right: scaled(right, (half * canvas.width) / canvas.height), up: scaled(up, half) };
  }

  // Find the ray from the camera through the pointer's position on the canvas.
  function pointerRay(event) {
    const view = camera();
    const x = (2 * event.offsetX) / canvas.clientWidth - 1;
    const y = 1 - (2 * event.offsetY) / canvas.clientHeight;
    return { ...view, ray: add(add(view.forward, view.right, x), view.up, y) };
  }

  // Keep the ball at its original depth while dragging. Handle ball drags before `orbit`
  // so dragging elsewhere still rotates the camera.
  const ball = { position: [1.4, 1.6, 0], velocity: [0, 0, 0], held: null, target: null, idleSeconds: Infinity };
  canvas.addEventListener('pointerdown', (event) => {
    const { eye, ray, forward } = pointerRay(event);
    const offset = add(ball.position, eye, -1);
    const nearest = dot(offset, ray) / dot(ray, ray);
    const gap = Math.hypot(...add(offset, ray, -nearest));
    if (!controls.ball.checked || nearest <= 0 || gap > 1.3 * BALL_RADIUS) return;
    event.stopImmediatePropagation();
    canvas.setPointerCapture(event.pointerId);
    ball.held = { pointer: event.pointerId, depth: dot(offset, forward) };
    ball.target = ball.position;
  });
  canvas.addEventListener('pointermove', (event) => {
    if (ball.held?.pointer !== event.pointerId) return;
    event.stopImmediatePropagation();
    const { eye, ray } = pointerRay(event);
    ball.target = add(eye, ray, ball.held.depth);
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
    const { eye, right, up, forward } = camera();
    const pixel = (2 * Math.tan(FIELD_OF_VIEW / 2)) / canvas.height;
    device.queue.writeBuffer(viewBuffer, 0, new Float32Array([
      ...eye, pixel,
      ...right, Number(controls.detail.value),
      ...up, (DETAIL_SPEED * time) % DETAIL_WIDTH,
      ...forward, box.spacing,
      ...box.origin, controls.ball.checked ? BALL_RADIUS : 0,
      ...ball.position, 10,
    ]));
  }

  // Show how much of the flow imbalance remains after the pressure correction and how
  // large the worst imbalance is as a percentage of one cell's volume per step.
  const reader = new OutflowReader(device, CELLS);
  let lastReport = -Infinity;
  async function report() {
    const { before, after } = await reader.read();
    document.querySelector('#left').textContent = before.average > 0 ? `${((100 * after.average) / before.average).toFixed(0)}%` : '–';
    document.querySelector('#worst').textContent = `${(100 * after.worst * STEP).toFixed(1)}%`;
  }

  // Round elapsed time to the nearest whole step and carry the difference into the next
  // frame. This keeps small timing variations near 60 Hz from causing extra steps.
  // Start one step ahead so the first frame always has smoke to draw.
  let owed = 1;
  function drawFrame(dt) {
    const { views, group } = fitCanvas();
    owed = Math.min(owed + dt / STEP, MOST_STEPS + 0.49);
    const steps = Math.round(owed);
    owed -= steps;
    for (let i = 0; i < steps; i++) writeStep(i);
    writeView();

    const encoder = device.createCommandEncoder();
    const clock = steps > 0 ? timer : null;
    const physics = encoder.beginComputePass({ timestampWrites: clock?.writes(0) });
    for (let i = 0; i < steps; i++) box.step(physics, i);
    box.shade(physics);
    physics.end();

    // Read back at most once a second and wait for the previous copy to finish.
    const now = performance.now();
    const reports = steps > 0 && reader.idle && now - lastReport > 1000;
    if (reports) {
      lastReport = now;
      const checking = encoder.beginComputePass();
      box.measureLeft(checking);
      checking.end();
      reader.copy(encoder, box);
    }

    // Measure drawing from the start of `march` to the end of `paint`.
    const { querySet, beginningOfPassWriteIndex, endOfPassWriteIndex } = clock?.writes(2) ?? {};
    const attachment = (view) => ({ view, loadOp: 'clear', storeOp: 'store' });
    const marching = encoder.beginRenderPass({
      colorAttachments: views.map(attachment),
      timestampWrites: clock ? { querySet, beginningOfPassWriteIndex } : undefined,
    });
    marching.setPipeline(march);
    marching.setBindGroup(0, marchGroup);
    marching.draw(3);
    marching.end();
    const painting = encoder.beginRenderPass({
      colorAttachments: [attachment(context.getCurrentTexture().createView({ format: linearFormat }))],
      timestampWrites: clock ? { querySet, endOfPassWriteIndex } : undefined,
    });
    painting.setPipeline(paint);
    painting.setBindGroup(0, group);
    painting.draw(3);
    painting.end();

    clock?.resolve(encoder);
    device.queue.submit([encoder.finish()]);
    clock?.collect();
    if (reports) report().catch(showFailure);
  }
  runFrames({ canvas, device, isLost, timer, longestStep: MOST_STEPS * STEP, draw: drawFrame });
}

main().catch(showFailure);

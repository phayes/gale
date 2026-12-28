// Drop shapes from the Rapier physics engine into grass, leaves and smoke. Every effect
// reacts to one list of shapes, uploaded once per frame.
//
// Run `cargo run --locked --example link_demo` from the repository root to build the
// shaders, then serve `demo/` and open `tumble.html`. Add `?own-loop` to the address to use
// the shaders for browsers that can't pass a pointer to a storage buffer.

import {
  GpuTimer, SCRATCH_FEATURE, drawingTargets, limit, loadShader, openDevice, orbit, runFrames, showFailure,
} from './common.js';
import { MOST_STEPS, STEP, createGasGrid } from './gas_grid.js';
import { packSolids, solidsBufferSize } from './scene_solids.mjs';
import { bindGroup, computeMaker } from './sea.js';
import { createWorld } from './tumble_world.mjs';
import { add, aim, pointerRay, stepCounter } from './volume_view.js';
import { bakeWind } from './wind.js';

const canvas = document.querySelector('#view');
const controls = document.querySelector('#controls');

const BLADES = 80_000;
const LEAVES = 1100;
// Sizes in bytes of one blade, one leaf and the uniform structs in the `tumble_` shaders.
const BLADE_BYTES = 16;
const LEAF_BYTES = 48;
const VIEW_BYTES = 64;
const STEP_BYTES = 96;
const SMOKE_BYTES = 64;
// Triangle vertices per shape, matching `solid_vertex` in `tumble_draw.wesl`.
const SOLID_VERTICES = 6 * 6 * 9 * 9;

// Match these three to `tumble_scene.wesl`. Distances are in metres.
const CLEARING = [0.9, 0.3];
const CELLS = [48, 48, 48];
const SPACING = 0.1;

const SAMPLES = 4;
const LOOK_AT = [0.25, 0.7, 0.15];
// Colour of the distant ground after tone mapping in `tumble_draw.wesl`.
const BACKGROUND = { r: 0.55, g: 0.63, b: 0.68, a: 1 };
// Distance in metres over which the wind pattern repeats.
const WIND_PERIOD = 40;

// Load the shaders that suit this browser. Both sets read the same buffer.
async function loadShaders(device) {
  const canPassBuffers = navigator.gpu.wgslLanguageFeatures?.has(SCRATCH_FEATURE);
  const useOwnLoop = !canPassBuffers || new URLSearchParams(location.search).has('own-loop');
  const reactive = ['tumble_grass', 'tumble_leaves', 'tumble_smoke_step', 'tumble_draw'];
  const names = reactive.map((name) => (useOwnLoop ? `${name}_own_loop` : name));
  return Promise.all([...names, 'tumble_smoke_draw', 'gas_passes', 'bake_wind'].map((name) => loadShader(device, name)));
}

async function main() {
  const { device, timed, isLost } = await openDevice();
  const context = canvas.getContext('webgpu');
  const format = navigator.gpu.getPreferredCanvasFormat();
  const linearFormat = `${format}-srgb`;
  context.configure({ device, format, viewFormats: [linearFormat], alphaMode: 'opaque' });
  const [world, [grassShader, leafShader, smokeShader, drawShader, smokeDrawShader, sharedGas, bake]] = await Promise.all([
    createWorld(STEP), loadShaders(device),
  ]);

  const buffer = (label, size, usage) => device.createBuffer({ label, size, usage: usage | GPUBufferUsage.COPY_DST });
  const viewBuffer = buffer('view', VIEW_BYTES, GPUBufferUsage.UNIFORM);
  const stepBuffer = buffer('step', STEP_BYTES, GPUBufferUsage.UNIFORM);
  const blades = buffer('blades', BLADES * BLADE_BYTES, GPUBufferUsage.STORAGE);
  const leaves = buffer('leaves', LEAVES * LEAF_BYTES, GPUBufferUsage.STORAGE);

  // The one list of shapes. Grass, leaves, smoke and drawing all bind this buffer.
  const solids = buffer('solids', solidsBufferSize(world.count), GPUBufferUsage.STORAGE);

  const compute = computeMaker(device);
  const targets = [{ format: linearFormat }];
  const render = (vertex, fragment, topology, cullMode) => device.createRenderPipelineAsync({
    label: vertex,
    layout: 'auto',
    vertex: { module: drawShader, entryPoint: vertex },
    fragment: { module: drawShader, entryPoint: fragment, targets },
    primitive: { topology, cullMode },
    depthStencil: { format: 'depth32float', depthCompare: 'greater', depthWriteEnabled: true },
    multisample: { count: SAMPLES },
  });
  const behind = { srcFactor: 'one', dstFactor: 'src-alpha' };
  const [gas, wind, stepGrass, stepLeaves, drawSolids, drawGrass, drawLeaves, drawGround, drawSmoke] = await Promise.all([
    createGasGrid(device, [sharedGas, smokeShader], {
      cells: CELLS, spacing: SPACING, stepBytes: SMOKE_BYTES, sweeps: 8, relaxation: 1.7, extras: { push: { 21: solids } },
    }),
    bakeWind(device, bake),
    compute(grassShader, 'step_grass'),
    compute(leafShader, 'step_leaves'),
    render('solid_vertex', 'paint_solid', 'triangle-list', 'back'),
    render('grass_vertex', 'paint_thin', 'triangle-strip', 'none'),
    render('leaf_vertex', 'paint_thin', 'triangle-list', 'none'),
    render('ground_vertex', 'paint_ground', 'triangle-list', 'none'),
    device.createRenderPipelineAsync({
      label: 'smoke',
      layout: 'auto',
      vertex: { module: smokeDrawShader, entryPoint: 'screen_vertex' },
      fragment: { module: smokeDrawShader, entryPoint: 'blend_smoke', targets: [{ format: linearFormat, blend: { color: behind, alpha: behind } }] },
    }),
  ]);

  // Each pipeline's layout holds only the bindings that its entry point uses.
  const group = (pipeline, uses) => bindGroup(device, pipeline.getBindGroupLayout(0), (
    Object.entries(uses).map(([at, use]) => ({ at: Number(at), use }))
  ));
  const windUses = Object.fromEntries(wind.map(({ binding, resource }) => [binding, resource]));
  const grassGroup = group(stepGrass, { 0: stepBuffer, 1: blades, 21: solids, ...windUses });
  const leafGroup = group(stepLeaves, { 0: stepBuffer, 1: leaves, 21: solids, ...windUses });
  const lit = { 0: viewBuffer, 5: gas.gas, 6: gas.smooth, 21: solids };
  const draws = [
    [drawSolids, group(drawSolids, lit), SOLID_VERTICES, world.count],
    [drawGrass, group(drawGrass, { 0: viewBuffer, 1: blades, 21: solids }), 7, BLADES],
    [drawLeaves, group(drawLeaves, { 0: viewBuffer, 2: leaves, 21: solids }), 6, LEAVES],
    [drawGround, group(drawGround, lit), 6, 1],
  ];

  const timer = timed ? new GpuTimer(device) : null;
  controls.addEventListener('submit', (event) => event.preventDefault());
  const showValues = () => { controls.speed.value = `${Number(controls.wind.value).toFixed(1)} m/s`; };
  controls.addEventListener('input', showValues);
  showValues();
  controls.drop.addEventListener('click', () => world.drop());
  controls.teleport.addEventListener('click', () => world.teleport());

  const look = { yaw: 0.45, pitch: 0.3, distance: 8.2 };
  const camera = () => {
    // Pull the camera back in portrait view to keep the scene in frame.
    const distance = look.distance * Math.max(1, (1.2 * canvas.height) / canvas.width);
    return aim(canvas, { ...look, distance }, LOOK_AT, () => 0.15);
  };

  // Handle a grab before `orbit` sees the event. The held point keeps its distance from the
  // camera. A miss lets the camera rotate.
  let held = null;
  canvas.addEventListener('pointerdown', (event) => {
    if (held) return;
    const view = camera();
    const depth = world.grab(view.eye, pointerRay(canvas, view, event));
    if (depth === null) return;
    event.stopImmediatePropagation();
    canvas.setPointerCapture(event.pointerId);
    held = { pointer: event.pointerId, depth };
  });
  canvas.addEventListener('pointermove', (event) => {
    if (held?.pointer !== event.pointerId) return;
    event.stopImmediatePropagation();
    const view = camera();
    const [x, y, z] = add(view.eye, pointerRay(canvas, view, event), held.depth);
    world.drag([limit(x, -4, 4), limit(y, 0.1, 4), limit(z, -4, 4)]);
  });
  for (const name of ['pointerup', 'pointercancel']) {
    canvas.addEventListener(name, (event) => {
      if (held?.pointer !== event.pointerId) return;
      held = null;
      world.release();
    });
  }
  orbit(canvas, look, { nearest: 3, furthest: 16, lowest: 0.03 });

  // Match the field order and alignment of `TumbleStep` and its `Wind`.
  const stepData = new ArrayBuffer(STEP_BYTES);
  const floats = new Float32Array(stepData);
  const integers = new Uint32Array(stepData);
  const drift = [0, 0, 0];
  let updates = 0;
  function writeStep(dt, velocity) {
    // Carry the gusts along with the wind and wrap them where the pattern repeats.
    velocity.forEach((v, i) => { drift[i] = (((drift[i] + v * dt) % WIND_PERIOD) + WIND_PERIOD) % WIND_PERIOD; });
    const speed = Math.hypot(...velocity);
    floats[0] = dt;
    integers[1] = updates;
    floats.set([...velocity, 0.6 * speed], 4);
    floats.set([...drift, 0.25 * speed], 8);
    floats.set([WIND_PERIOD, WIND_PERIOD, WIND_PERIOD], 12);
    integers.set([8, 8, 8], 16);
    integers.set([24, 24, 24], 20);
    device.queue.writeBuffer(stepBuffer, 0, stepData);
    updates++;
  }

  // Settings for one step of the smoke, in the order of `TumbleSmoke`. Material values follow
  // `GasMaterial`.
  let time = 0;
  function writeSmokeStep(index, steps, velocity) {
    time += STEP;
    const material = [290, 9.8, 0.2, 3, 0.12, 0.005, 0.4];
    gas.writeStep(index, new Float32Array([...velocity, STEP, time, (steps - 1 - index) * STEP, 0, 0, ...material, 0]));
  }

  // Advance the physics engine, then upload its shapes and the settings for each effect.
  let engineTime = 0;
  function update(steps) {
    const start = performance.now();
    for (let i = 0; i < steps; i++) world.step();
    engineTime += 0.05 * (performance.now() - start - engineTime);
    document.querySelector('#engine').textContent = `${engineTime.toFixed(1)} ms`;

    device.queue.writeBuffer(solids, 0, packSolids(world.solids()));
    const speed = Number(controls.wind.value);
    const velocity = [0.96 * speed, 0, 0.28 * speed];
    writeStep(steps * STEP, velocity);
    for (let i = 0; i < steps; i++) writeSmokeStep(i, steps, velocity.map((value) => 0.5 * value));
  }

  function simulate(encoder, steps, clock) {
    const pass = encoder.beginComputePass({ timestampWrites: clock?.writes(0) });
    for (const [pipeline, uses, count] of [[stepGrass, grassGroup, BLADES], [stepLeaves, leafGroup, LEAVES]]) {
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, uses);
      pass.dispatchWorkgroups(Math.ceil(count / 64));
    }
    for (let i = 0; i < steps; i++) gas.step(pass, i);
    pass.end();
  }

  // Draw the solid scene, then the smoke over it. Rebuild the smoke's bind group whenever the
  // canvas changes size and brings a new depth texture.
  const fitCanvas = drawingTargets(device, canvas, linearFormat, SAMPLES);
  let smokeDepth;
  let smokeGroup;
  function drawScene(encoder, { colour, depth }, clock) {
    if (depth !== smokeDepth) {
      smokeDepth = depth;
      smokeGroup = group(drawSmoke, { 0: viewBuffer, 5: gas.gas, 6: gas.smooth, 7: depth.createView() });
    }
    const { querySet, beginningOfPassWriteIndex, endOfPassWriteIndex } = clock?.writes(2) ?? {};
    const picture = context.getCurrentTexture().createView({ format: linearFormat });
    const scene = encoder.beginRenderPass({
      colorAttachments: [{ view: colour.createView(), resolveTarget: picture, clearValue: BACKGROUND, loadOp: 'clear', storeOp: 'discard' }],
      depthStencilAttachment: { view: depth.createView(), depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' },
      timestampWrites: clock ? { querySet, beginningOfPassWriteIndex } : undefined,
    });
    for (const [pipeline, uses, vertices, instances] of draws) {
      scene.setPipeline(pipeline);
      scene.setBindGroup(0, uses);
      scene.draw(vertices, instances);
    }
    scene.end();
    const smoke = encoder.beginRenderPass({
      colorAttachments: [{ view: picture, loadOp: 'load', storeOp: 'store' }],
      timestampWrites: clock ? { querySet, endOfPassWriteIndex } : undefined,
    });
    smoke.setPipeline(drawSmoke);
    smoke.setBindGroup(0, smokeGroup);
    smoke.draw(3);
    smoke.end();
  }

  const countSteps = stepCounter(STEP, MOST_STEPS);
  function drawFrame(dt) {
    const sized = fitCanvas();
    const { eye, forward, right, up } = camera();
    device.queue.writeBuffer(viewBuffer, 0, new Float32Array([...eye, 0, ...forward, 0, ...right, 0, ...up, 0]));

    const encoder = device.createCommandEncoder();
    const steps = countSteps(dt);
    const clock = steps > 0 ? timer : null;
    if (steps > 0) {
      update(steps);
      simulate(encoder, steps, clock);
    }
    drawScene(encoder, sized, clock);
    clock?.resolve(encoder);
    device.queue.submit([encoder.finish()]);
    clock?.collect();
  }
  runFrames({ canvas, device, isLost, timer, longestStep: MOST_STEPS * STEP, draw: drawFrame });
}

main().catch(showFailure);

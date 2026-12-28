// Drop objects into grass, leaves and smoke. Rapier moves the objects and all three effects
// read the same shape list, uploaded once per frame.
//
// Build the shaders with `cargo run --locked --example link_demo` from the repository root.
// Serve `demo/` and open `tumble.html`. Add `?own-loop` to try the fallback for browsers
// that cannot pass storage buffer pointers.

import {
  GpuTimer, drawingTargets, limit, loadShader, openDevice, orbit, runFrames, showFailure,
} from './common.js';
import { MOST_STEPS, STEP, createCover } from './gas_grid.js';
import { packSolids, solidsBufferSize } from './scene_solids.mjs';
import { bindGroup, computeMaker } from './sea.js';
import {
  BLADE_BYTES, LEAF_BYTES, STEP_BYTES, WIND_PERIOD, canPassBuffers, createShapeLookup, createTumbleSmoke, reactiveShader,
  smokeSettings, stepSettings,
} from './tumble_effects.js';
import { createWorld } from './tumble_world.mjs';
import { add, aim, pointerRay, stepCounter } from './volume_view.js';
import { bakeWind } from './wind.js';

const canvas = document.querySelector('#view');
const controls = document.querySelector('#controls');

const BLADES = 80_000;
const LEAVES = 1100;
// Size of `TumbleView` in bytes.
const VIEW_BYTES = 64;
// Each shape has six faces with 9 × 9 quads per face and six vertices per quad. Match
// `solid_vertex` in `tumble_draw.wesl`.
const SOLID_VERTICES = 6 * 6 * 9 * 9;

const SAMPLES = 4;
const LOOK_AT = [0.25, 0.7, 0.15];
// Approximate the distant ground colour after `tumble_draw.wesl` adjusts it for display.
const BACKGROUND = { r: 0.55, g: 0.63, b: 0.68, a: 1 };

// Choose shaders based on browser support for storage buffer pointers. Both versions use the
// same shape buffer.
async function loadShaders(device) {
  const useOwnLoop = new URLSearchParams(location.search).has('own-loop') || !canPassBuffers();
  const reactive = ['tumble_grass', 'tumble_leaves', 'tumble_smoke_step', 'tumble_draw'];
  const names = reactive.map((name) => reactiveShader(name, useOwnLoop));
  const lookup = useOwnLoop ? [] : ['tumble_near'];
  return Promise.all([...names, 'tumble_smoke_draw', 'gas_passes', 'bake_wind', ...lookup].map((name) => loadShader(device, name)));
}

async function main() {
  const { device, timed, isLost } = await openDevice();
  const context = canvas.getContext('webgpu');
  const format = navigator.gpu.getPreferredCanvasFormat();
  const linearFormat = `${format}-srgb`;
  context.configure({ device, format, viewFormats: [linearFormat], alphaMode: 'opaque' });
  const [world, [grassShader, leafShader, smokeShader, drawShader, smokeDrawShader, sharedGas, bake, nearShader]] = await Promise.all([
    createWorld(STEP), loadShaders(device),
  ]);

  const buffer = (label, size, usage) => device.createBuffer({ label, size, usage: usage | GPUBufferUsage.COPY_DST });
  const viewBuffer = buffer('view', VIEW_BYTES, GPUBufferUsage.UNIFORM);
  const stepBuffer = buffer('step', STEP_BYTES, GPUBufferUsage.UNIFORM);
  const blades = buffer('blades', BLADES * BLADE_BYTES, GPUBufferUsage.STORAGE);
  const leaves = buffer('leaves', LEAVES * LEAF_BYTES, GPUBufferUsage.STORAGE);

  // Share this shape buffer across the grass, leaf, smoke and drawing passes.
  const solids = buffer('solids', solidsBufferSize(world.count), GPUBufferUsage.STORAGE);
  const lookup = await createShapeLookup(device, nearShader, solids);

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
    createTumbleSmoke(device, [sharedGas, smokeShader], lookup.uses),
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

  // The smoke has no fine curls, so there is no need to search beyond each block.
  const cover = await createCover(device, sharedGas, gas, { cover_margin: 0 });

  // Bind only the resources the pipeline's entry point uses.
  const group = (pipeline, uses) => bindGroup(device, pipeline.getBindGroupLayout(0), (
    Object.entries(uses).map(([at, use]) => ({ at: Number(at), use }))
  ));
  const windUses = Object.fromEntries(wind.map(({ binding, resource }) => [binding, resource]));
  const grassGroup = group(stepGrass, { 0: stepBuffer, 1: blades, ...lookup.uses, ...windUses });
  const leafGroup = group(stepLeaves, { 0: stepBuffer, 1: leaves, ...lookup.uses, ...windUses });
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

  // Try to grab an object before `orbit` handles the event. Drag at the original depth along
  // the camera axis. A miss lets the user rotate the camera.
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

  const drift = [0, 0, 0];
  let frame = 0;
  let time = 0;
  function writeSettings(steps) {
    // Move the gust pattern with the wind. Wrap each offset at the repeat distance.
    const speed = Number(controls.wind.value);
    const velocity = [0.96 * speed, 0, 0.28 * speed];
    const dt = steps * STEP;
    velocity.forEach((v, i) => { drift[i] = (((drift[i] + v * dt) % WIND_PERIOD) + WIND_PERIOD) % WIND_PERIOD; });
    device.queue.writeBuffer(stepBuffer, 0, stepSettings({ dt, frame, velocity, drift }));
    frame++;

    // Use one or two fixed steps per update for smoke. Halve the wind speed to keep the
    // plume upright.
    const breeze = velocity.map((value) => 0.5 * value);
    for (let i = 0; i < steps; i++) {
      time += STEP;
      gas.writeStep(i, smokeSettings({ velocity: breeze, time, secondsAgo: (steps - 1 - i) * STEP }));
    }
  }

  // Finish all physics steps before uploading the frame's shapes and effect settings.
  let engineTime = 0;
  function update(steps) {
    const start = performance.now();
    for (let i = 0; i < steps; i++) world.step();
    engineTime += 0.05 * (performance.now() - start - engineTime);
    document.querySelector('#engine').textContent = `${engineTime.toFixed(1)} ms`;

    device.queue.writeBuffer(solids, 0, packSolids(world.solids()));
    writeSettings(steps);
  }

  function simulate(encoder, steps, clock) {
    const pass = encoder.beginComputePass({ timestampWrites: clock?.writes(0) });
    lookup.record(pass);
    for (const [pipeline, uses, count] of [[stepGrass, grassGroup, BLADES], [stepLeaves, leafGroup, LEAVES]]) {
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, uses);
      pass.dispatchWorkgroups(Math.ceil(count / 64));
    }
    for (let i = 0; i < steps; i++) gas.step(pass, i);
    cover.record(pass);
    pass.end();
  }

  // Draw the smoke last so it can stop at visible surfaces. Resizing the canvas replaces the
  // depth texture, so bind the new texture before drawing smoke.
  const fitCanvas = drawingTargets(device, canvas, linearFormat, SAMPLES);
  let smokeDepth;
  let smokeGroup;
  function drawScene(encoder, { colour, depth }, clock) {
    if (depth !== smokeDepth) {
      smokeDepth = depth;
      smokeGroup = group(drawSmoke, { 0: viewBuffer, 5: gas.gas, 6: gas.smooth, 7: depth.createView(), 8: cover.cover });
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

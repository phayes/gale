// Drag a soft object to stretch it, or drag empty space to orbit the camera.
// Run `cargo run --locked --example link_demo` from the repository root to build
// the shaders, then serve `demo/` and open `soft.html`.

import {
  GpuTimer, SCRATCH_FEATURE, drawingTargets, fail, limit, loadConstants, loadShader, openDevice, orbit, runFrames, showFailure,
} from './common.js';
import { bindGroup, computeMaker } from './sea.js';
import { SHAPES, createShapes, fastestGroup, pick } from './soft_shapes.js';
import { add, aim, pointerRay, stepCounter } from './volume_view.js';

const canvas = document.querySelector('#view');
const controls = document.querySelector('#controls');

// Fixed duration of a physics step in seconds.
const STEP = 1 / 240;
// Limit the work needed to catch up after a slow frame.
const MOST_STEPS = 10;

// Pause after `REST_FRAMES` consecutive frames with no motion above `REST_SPEED` metres per second.
// Grabbing an object or changing a control resumes updates.
const REST_SPEED = 0.02;
const REST_FRAMES = 30;

// Buffer sizes in bytes, including padding for `SoftStep`, `SoftView` and
// one `ParticleState_3d`.
const STEP_BYTES = 48;
const VIEW_BYTES = 64;
const POINT_BYTES = 32;

// Samples per pixel to smooth the outlines of the objects.
const SAMPLES = 4;
// Point in metres that the camera orbits.
const LOOK_AT = [0, 0.3, 0];
// Maximum speed of the drag target in metres per second.
const FASTEST = 5;
// Use the colour of the distant floor after tone mapping in `soft_draw.wesl`.
const BACKGROUND = { r: 0.55, g: 0.63, b: 0.68, a: 1 };

async function main() {
  if (navigator.gpu && !navigator.gpu.wgslLanguageFeatures?.has(SCRATCH_FEATURE)) {
    fail(`Soft objects need a browser with the WGSL feature ${SCRATCH_FEATURE}.`);
  }
  const { device, timed, isLost } = await openDevice();
  const context = canvas.getContext('webgpu');
  const format = navigator.gpu.getPreferredCanvasFormat();
  const linearFormat = `${format}-srgb`;
  context.configure({ device, format, viewFormats: [linearFormat], alphaMode: 'opaque' });
  const [constants, stepShader, drawShader] = await Promise.all([
    loadConstants(), loadShader(device, 'soft_step'), loadShader(device, 'soft_draw'),
  ]);

  const { count, shapes, rest, indices, indexCount, poseBytes } = createShapes(device);
  const buffer = (label, size, usage) => device.createBuffer({ label, size, usage });
  const uniform = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
  const viewBuffer = buffer('view', VIEW_BYTES, uniform);
  const points = buffer('points', count * POINT_BYTES, GPUBufferUsage.STORAGE);
  const poses = [0, 1].map((i) => buffer(`poses ${i}`, poseBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC));

  // Give each step its own drag target so the object can follow the pointer
  // even when several steps run before the next frame.
  const stepBuffers = Array.from({ length: MOST_STEPS }, (_, i) => buffer(`soft step ${i}`, STEP_BYTES, uniform));

  // Share one set of buffers between both draws. The floor uses only a subset.
  const drawLayout = device.createBindGroupLayout({
    entries: ['uniform', 'uniform', ...Array(3).fill('read-only-storage')].map((type, binding) => (
      { binding, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type } }
    )),
  });
  const render = (vertex, fragment, cullMode) => device.createRenderPipelineAsync({
    label: vertex,
    layout: device.createPipelineLayout({ bindGroupLayouts: [drawLayout] }),
    vertex: { module: drawShader, entryPoint: vertex },
    fragment: { module: drawShader, entryPoint: fragment, targets: [{ format: linearFormat }] },
    primitive: { cullMode },
    depthStencil: { format: 'depth32float', depthCompare: 'greater', depthWriteEnabled: true },
    multisample: { count: SAMPLES },
  });
  const [step, drawFloor, drawObjects] = await Promise.all([
    computeMaker(device)(stepShader, 'step_objects', 'auto', constants.soft_step),
    render('floor_vertex', 'paint_floor', 'none'),
    render('object_vertex', 'paint_object', 'back'),
  ]);

  // Alternate the pose buffers so each step reads a complete snapshot of all
  // objects while writing their next poses.
  const stepGroups = stepBuffers.map((settings) => [0, 1].map((now) => bindGroup(device, step.getBindGroupLayout(0), [
    shapes, settings, rest, points, poses[now], poses[1 - now],
  ])));
  const drawGroups = poses.map((pose) => bindGroup(device, drawLayout, [shapes, viewBuffer, rest, points, pose]));
  let now = 0;

  const timer = timed ? new GpuTimer(device) : null;
  controls.addEventListener('submit', (event) => event.preventDefault());
  const showValues = () => {
    controls.soft.value = `× ${Number(controls.softness.value).toFixed(1)}`;
    controls.stretched.value = Number(controls.stretch.value).toFixed(1);
  };
  let stillFrames = 0;
  controls.addEventListener('input', () => {
    stillFrames = 0;
    showValues();
  });
  showValues();
  let restart = true;
  controls.drop.addEventListener('click', () => { restart = true; });

  const look = { yaw: 0.3, pitch: 0.36, distance: 3.7 };
  const camera = () => {
    // Pull the camera back in portrait view to keep the scene in frame.
    const distance = look.distance * Math.max(1, (1.2 * canvas.height) / canvas.width);
    return aim(canvas, { ...look, distance }, LOOK_AT, () => 0.1);
  };

  // Handle a grab before `orbit` sees the event. Dragging an object keeps its target
  // at the depth where the pointer hit it. A miss lets the camera rotate.
  const latestPoses = poseReader(device, poseBytes);
  let hold = null;
  canvas.addEventListener('pointerdown', (event) => {
    const view = camera();
    const ray = pointerRay(canvas, view, event);
    const found = latestPoses.data && !hold && pick(latestPoses.data, view.eye, ray);
    if (!found) return;
    event.stopImmediatePropagation();
    canvas.setPointerCapture(event.pointerId);
    const goal = add(view.eye, ray, found.depth);
    hold = { ...found, pointer: event.pointerId, goal, target: goal };
  });
  canvas.addEventListener('pointermove', (event) => {
    if (hold?.pointer !== event.pointerId) return;
    event.stopImmediatePropagation();
    const view = camera();
    hold.target = add(view.eye, pointerRay(canvas, view, event), hold.depth);
  });
  for (const name of ['pointerup', 'pointercancel']) {
    canvas.addEventListener(name, (event) => { if (hold?.pointer === event.pointerId) hold = null; });
  }
  orbit(canvas, look, { nearest: 1.8, furthest: 9, lowest: 0.03 });

  // Ease the target towards the pointer, keeping it above the floor and within reach.
  function moveHold() {
    const target = [limit(hold.target[0], -2.5, 2.5), limit(hold.target[1], 0.03, 2.5), limit(hold.target[2], -2.5, 2.5)];
    const gap = add(target, hold.goal, -1);
    const speed = Math.min(20 * Math.hypot(...gap), FASTEST);
    hold.goal = add(hold.goal, gap, (speed * STEP) / Math.max(Math.hypot(...gap), 1e-6));
  }

  // Write floats and integers into the same block in the order `SoftStep` expects.
  const stepData = new ArrayBuffer(STEP_BYTES);
  const floats = new Float32Array(stepData);
  const integers = new Uint32Array(stepData);

  // Remember which points were held when the shader last measured the reference shapes. A change in
  // grip changes the point weights, so the shader must measure again.
  let fittedHold = null;
  function writeStep(index) {
    if (restart) hold = null;
    if (hold) moveHold();
    floats.set([...(hold?.goal ?? [0, 0, 0]), STEP, ...(hold?.spot ?? [0, 0, 0])], 0);
    integers[7] = hold ? hold.object : 0xffffffff;
    floats.set([Number(controls.softness.value), Number(controls.stretch.value)], 8);
    integers[10] = Number(restart);
    integers[11] = Number(restart || hold !== fittedHold);
    fittedHold = hold;
    restart = false;
    device.queue.writeBuffer(stepBuffers[index], 0, stepData);
  }

  function writeView() {
    const { eye, right, up, forward } = camera();
    device.queue.writeBuffer(viewBuffer, 0, new Float32Array([...eye, 0, ...forward, 0, ...right, 0, ...up, 0]));
  }

  const fitCanvas = drawingTargets(device, canvas, linearFormat, SAMPLES);
  const countSteps = stepCounter(STEP, MOST_STEPS);
  function drawFrame(dt) {
    const { colour, depth } = fitCanvas();
    if (restart || hold) stillFrames = 0;
    const isResting = stillFrames >= REST_FRAMES;
    const steps = countSteps(isResting ? 0 : dt);
    for (let i = 0; i < steps; i++) writeStep(i);
    writeView();

    const encoder = device.createCommandEncoder();
    const clock = steps > 0 ? timer : null;
    if (isResting) timer?.add('physics', 0);
    if (steps > 0) {
      const physics = encoder.beginComputePass({ timestampWrites: clock?.writes(0) });
      physics.setPipeline(step);
      for (let i = 0; i < steps; i++) {
        physics.setBindGroup(0, stepGroups[i][now]);
        physics.dispatchWorkgroups(SHAPES.length);
        now = 1 - now;
      }
      physics.end();
    }
    const readPoses = steps > 0 ? latestPoses.copy(encoder, poses[now]) : null;

    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: colour.createView(),
        resolveTarget: context.getCurrentTexture().createView({ format: linearFormat }),
        clearValue: BACKGROUND,
        loadOp: 'clear',
        storeOp: 'discard',
      }],

      // Clear to the farthest depth. Nearer surfaces have larger depth values.
      depthStencilAttachment: { view: depth.createView(), depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'discard' },
      timestampWrites: clock?.writes(2),
    });
    pass.setBindGroup(0, drawGroups[now]);
    pass.setPipeline(drawObjects);
    pass.setIndexBuffer(indices, 'uint32');
    pass.drawIndexed(indexCount);
    pass.setPipeline(drawFloor);
    pass.draw(6);
    pass.end();
    clock?.resolve(encoder);
    device.queue.submit([encoder.finish()]);
    clock?.collect();
    readPoses?.().then(() => {
      stillFrames = fastestGroup(latestPoses.data, STEP) < REST_SPEED ? stillFrames + 1 : 0;
    }).catch(showFailure);
  }
  runFrames({ canvas, device, isLost, timer, longestStep: MOST_STEPS * STEP, draw: drawFrame });
}

// Keep a recent snapshot of group positions and rotations for pointer hits.
// Call `copy` while recording the frame and run its callback after submission.
// If a read is still pending, `copy` returns `null` and picking uses the last
// completed snapshot. Until the first read finishes, `data` is `null`.
function poseReader(device, size) {
  const readback = device.createBuffer({ label: 'pose copy', size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const reader = {
    data: null,
    copy(encoder, poses) {
      if (readback.mapState !== 'unmapped') return null;
      encoder.copyBufferToBuffer(poses, 0, readback, 0, size);
      return async () => {
        await readback.mapAsync(GPUMapMode.READ);
        reader.data = new Float32Array(readback.getMappedRange().slice(0));
        readback.unmap();
      };
    },
  };
  return reader;
}

main().catch(showFailure);

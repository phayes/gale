// Simulate cannon smoke on a grid that moves with the wind. Draw it over the ship and sea.

import { bindGroup, computeMaker } from './sea.js';
import { MOST_STEPS, STEP, createCurls, createGasGrid, gasPass, runPass, volumeTexture } from './gas_grid.js';
import { stepCounter } from './volume_view.js';

// Grid dimensions in cells and cell width in metres.
// Match `smoke_cells` and `smoke_spacing` in `ship_smoke.wesl`.
const CELLS = [160, 40, 160];
const SPACING = 0.8;

// Buffer sizes in bytes for `SmokeSettings` and `SmokeWindow`, respectively.
const SETTINGS_BYTES = 32;
const WINDOW_BYTES = 816;

// Keep simulating and drawing smoke for this many seconds after the latest order to fire.
const SMOKE_TIME = 60;

// Load these shaders in the order shown and pass them to `createShipSmoke`.
export const SMOKE_SHADERS = ['gas_passes', 'ship_smoke_step', 'ship_smoke_light', 'ship_smoke_draw', 'bake_curls'];

// Create the cannon smoke simulation and drawing passes. Supply `scene`, `view`, `ship`,
// `hullWidths` and `instances` in `buffers`. Pass the shadow map view and its comparison sampler
// in that order as `shadow`. Use the canvas view's texture format for `format`.
export async function createShipSmoke(device, [passes, stepShader, lightShader, drawShader, curlShader], buffers, shadow, format) {
  const { scene, view, ship, hullWidths, instances } = buffers;
  const smokeWindow = device.createBuffer({ label: 'smoke window', size: WINDOW_BYTES, usage: GPUBufferUsage.STORAGE });
  const compute = computeMaker(device);
  const render = (entryPoint, targets) => device.createRenderPipelineAsync({
    label: entryPoint,
    layout: 'auto',
    vertex: { module: drawShader, entryPoint: 'screen_vertex' },
    fragment: { module: drawShader, entryPoint, targets },
  });
  const over = { srcFactor: 'one', dstFactor: 'src-alpha' };
  const [grid, place, light, march, blend, { curls, repeating }] = await Promise.all([
    createGasGrid(device, [passes, stepShader], {
      cells: CELLS,
      spacing: SPACING,
      stepBytes: SETTINGS_BYTES,
      sweeps: 8,
      relaxation: 1.7,
      extras: { move: { 20: smokeWindow }, push: { 19: hullWidths, 20: smokeWindow, 21: ship } },
    }),
    compute(stepShader, 'place_smoke'),
    compute(lightShader, 'light_smoke'),
    render('march', [{ format: 'rgba16float' }, { format: 'r32float' }]),
    render('blend', [{ format, blend: { color: over, alpha: { srcFactor: 'zero', dstFactor: 'one' } } }]),
    createCurls(device, curlShader),
  ]);

  const lightCells = CELLS.map((n) => n / 2);
  const lit = volumeTexture(device, 'smoke light', 'rgba16float', lightCells).createView();
  const placing = grid.settings.map((settings) => gasPass(device, place, { 0: settings, 21: ship, 22: smokeWindow, 23: instances }));
  const lighting = gasPass(device, light, { 0: scene, 2: ship, 10: grid.smooth, 11: grid.gas, 12: lit, 20: smokeWindow });
  const shadowGroup = bindGroup(device, light.getBindGroupLayout(1), shadow);
  const shared = [
    { at: 0, use: scene }, { at: 1, use: view }, { at: 10, use: grid.smooth }, { at: 11, use: grid.gas }, { at: 12, use: lit },
    { at: 13, use: curls }, { at: 14, use: repeating }, { at: 20, use: smokeWindow },
  ];

  // Halve both dimensions, rounding up so an odd width or height keeps the last column or row.
  let targets;
  function fit(depth) {
    if (targets?.depth === depth) return;
    targets?.textures.forEach((texture) => texture.destroy());
    const textures = ['rgba16float', 'r32float'].map((one) => device.createTexture({
      label: 'ship smoke',
      size: [Math.ceil(depth.width / 2), Math.ceil(depth.height / 2)],
      format: one,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    }));
    const views = textures.map((texture) => texture.createView());
    const picture = { at: 15, use: depth.createView() };
    targets = {
      depth,
      textures,
      views,
      marching: bindGroup(device, march.getBindGroupLayout(0), [...shared, picture]),
      blending: bindGroup(device, blend.getBindGroupLayout(0), [...shared, picture, { at: 16, use: views[0] }, { at: 17, use: views[1] }]),
    };
  }

  let countSteps;
  const floats = new Float32Array(SETTINGS_BYTES / 4);
  const integers = new Uint32Array(floats.buffer);
  let isFresh = false;
  let age = Infinity;
  let time = 0;
  return {
    // Run `step`, `shade` and `draw` only while this is true.
    get isActive() { return age < SMOKE_TIME; },

    // Call once per order to fire. If smoke was inactive, force a step on the next frame
    // to clear the old smoke before drawing. Otherwise keep the smoke already in the air.
    fire() {
      if (!this.isActive) {
        isFresh = true;
        countSteps = stepCounter(STEP, MOST_STEPS);
        grid.clearPressure();
      }
      age = 0;
    },

    // Stop drawing and simulating smoke. The next order starts with clear air.
    clear() { age = Infinity; },

    // Record smoke updates for a frame lasting `dt` seconds. Pass wind along x and z in m/s.
    // Give `firingAges` in seconds since each side's last order at the end of the frame,
    // left (port) first and right (starboard) second.
    step(encoder, dt, wind, firingAges) {
      age += dt;
      const steps = countSteps(dt);
      for (let i = 0; i < steps; i++) {
        time += STEP;
        const left = (steps - 1 - i) * STEP;
        floats.set([...wind, firingAges[0] - left, firingAges[1] - left, STEP, time], 0);
        integers[6] = Number(isFresh);
        isFresh = false;
        grid.writeStep(i, floats);
        encoder.setPipeline(placing[i].pipeline);
        encoder.setBindGroup(0, placing[i].group);
        encoder.dispatchWorkgroups(1);
        grid.step(encoder, i);
      }
    },

    // Update the lighting once per frame after the smoke steps and the shadow map pass.
    shade(encoder) {
      encoder.setBindGroup(1, shadowGroup);
      runPass(encoder, lighting, lightCells);
    },

    // Draw smoke over `picture`. Pass the finished scene's multisampled depth texture as `depth`
    // so nearby objects hide smoke behind them. `timestampWrites` applies to the final pass.
    draw(encoder, picture, depth, timestampWrites) {
      fit(depth);
      const attachment = (use, loadOp) => ({ view: use, loadOp, storeOp: 'store' });
      const marching = encoder.beginRenderPass({ colorAttachments: targets.views.map((one) => attachment(one, 'clear')) });
      marching.setPipeline(march);
      marching.setBindGroup(0, targets.marching);
      marching.draw(3);
      marching.end();
      const blending = encoder.beginRenderPass({ colorAttachments: [attachment(picture, 'load')], timestampWrites });
      blending.setPipeline(blend);
      blending.setBindGroup(0, targets.blending);
      blending.draw(3);
      blending.end();
    },
  };
}

// Simulate cannon smoke on a grid that moves with the wind. Draw it over the ship and sea.

import { bindGroup, computeMaker } from './sea.js';
import { MOST_STEPS, STEP, createGasGrid, gasPass, runPass, volumeTexture } from './gas_grid.js';
import { createOverlay } from './ship_overlay.js';
import { stepCounter } from './volume_view.js';

// Grid dimensions in cells and cell width in metres.
// Match `smoke_cells` and `smoke_spacing` in `ship_smoke.wesl`.
const CELLS = [160, 40, 160];
const SPACING = 0.8;

// Buffer sizes in bytes for `SmokeSettings` and `SmokeWindow`, respectively.
const SETTINGS_BYTES = 32;
export const WINDOW_BYTES = 816;

// Run `HOT_PAIRS` pairs of pressure passes per step for `HOT_TIME` seconds after the most recent
// firing order. As the smoke cools, switch to `COLD_PAIRS`
// to save work.
const HOT_PAIRS = 2;
const COLD_PAIRS = 1;
const HOT_TIME = 4;

// Check for smoke and heat at most once every `CHECK_INTERVAL` seconds.
// To stop early, require clear readings spanning at least `REST_TIME` seconds.
const CHECK_INTERVAL = 0.25;
const REST_TIME = 0.5;

// The guns fire in sequence. Allow this many seconds after the latest order
// for the last gun to finish releasing gas before checking the grid.
// Keep this in sync with `broadside_time` in `ship_guns.wesl`.
const BROADSIDE_TIME = 3;

// Limit the simulation to this many seconds after the latest order to fire,
// even if smoke remains or the GPU check fails.
const LONGEST_TIME = 60;

// Load these shaders in the order shown and pass them to `createShipSmoke`.
export const SMOKE_SHADERS = ['gas_passes', 'ship_smoke_step', 'ship_smoke_light', 'ship_smoke_draw'];

// Check for smoke and heat without holding up the next frame. Call `record`
// before submitting the frame and `read` afterwards. Call `reset` on each
// order to fire and whenever you clear the smoke.
class SmokeCheck {
  constructor(device, pipeline, gas) {
    const { STORAGE, COPY_SRC, COPY_DST, MAP_READ } = GPUBufferUsage;
    this.found = device.createBuffer({ label: 'smoke left', size: 4, usage: STORAGE | COPY_SRC | COPY_DST });
    this.readback = device.createBuffer({ label: 'smoke left copy', size: 4, usage: COPY_DST | MAP_READ });
    this.pass = gasPass(device, pipeline, { 3: gas, 24: this.found });
    this.isBusy = false;
    this.round = 0;
    this.reset();
  }

  // Start a new round of checks. Discard past results and ignore any
  // result still pending from the previous round.
  reset() {
    this.round++;
    this.last = -Infinity;
    this.emptySince = null;
    this.recorded = null;
  }

  // Queue a grid check when one is due and the previous read has finished.
  // Pass the time since the latest order to fire in seconds as `age`.
  record(encoder, age) {
    if (this.isBusy || age < BROADSIDE_TIME || age - this.last < CHECK_INTERVAL) return;
    this.last = age;
    this.recorded = { age, round: this.round };
    encoder.clearBuffer(this.found);
    const looking = encoder.beginComputePass();
    runPass(looking, this.pass, CELLS);
    looking.end();
    encoder.copyBufferToBuffer(this.found, 0, this.readback, 0, 4);
  }

  // Read this frame's check after submission. Return true only if the latest
  // check and every check for at least `REST_TIME` seconds found all cells
  // below both thresholds. Return false if there's no new result.
  async read() {
    const sample = this.recorded;
    if (!sample) return false;
    this.recorded = null;
    this.isBusy = true;
    try {
      await this.readback.mapAsync(GPUMapMode.READ);
      const [left] = new Uint32Array(this.readback.getMappedRange());
      this.readback.unmap();

      // A new order to fire or a call to `clear` makes this result obsolete.
      if (sample.round !== this.round) return false;
      this.emptySince = left ? null : this.emptySince ?? sample.age;
      return !left && sample.age - this.emptySince >= REST_TIME;
    } catch (error) {
      console.warn('Could not check for remaining smoke.', error);
      return false;
    } finally {
      this.isBusy = false;
    }
  }
}

// Create controls to simulate, light and draw cannon smoke. Pass the shaders in the order
// listed in `SMOKE_SHADERS`. Include `scene`, `view`, `ship`, `hullWidths` and `instances`
// in `buffers`. Use the result of `createCurls` for `detail`. For `shadow`, pass the shadow
// map view followed by its comparison sampler. Set `format` to the canvas view's texture format.
export async function createShipSmoke(device, [passes, stepShader, lightShader, drawShader], buffers, detail, shadow, format) {
  const { scene, view, ship, hullWidths, instances } = buffers;
  const smokeWindow = device.createBuffer({ label: 'smoke window', size: WINDOW_BYTES, usage: GPUBufferUsage.STORAGE });
  const compute = computeMaker(device);
  const [grid, place, find, light] = await Promise.all([
    createGasGrid(device, [passes, stepShader], {
      cells: CELLS,
      spacing: SPACING,
      stepBytes: SETTINGS_BYTES,
      pairs: HOT_PAIRS,
      extras: { move: { 20: smokeWindow }, push: { 19: hullWidths, 20: smokeWindow, 21: ship } },
    }),
    compute(stepShader, 'place_smoke'),
    compute(stepShader, 'find_smoke'),
    compute(lightShader, 'light_smoke'),
  ]);

  const lightCells = CELLS.map((n) => n / 2);
  const lit = volumeTexture(device, 'smoke light', 'rgba16float', lightCells).createView();
  const placing = grid.settings.map((settings) => gasPass(device, place, { 0: settings, 21: ship, 22: smokeWindow, 23: instances }));
  const lighting = gasPass(device, light, { 0: scene, 2: ship, 10: grid.smooth, 11: grid.gas, 12: lit, 20: smokeWindow });
  const shadowGroup = bindGroup(device, light.getBindGroupLayout(1), shadow);
  const draw = await createOverlay(device, 'ship smoke', drawShader, [
    { at: 0, use: scene }, { at: 1, use: view }, { at: 10, use: grid.smooth }, { at: 11, use: grid.gas }, { at: 12, use: lit },
    { at: 13, use: detail.curls }, { at: 14, use: detail.repeating }, { at: 20, use: smokeWindow },
  ], format);

  const check = new SmokeCheck(device, find, grid.gas);
  let countSteps;
  const floats = new Float32Array(SETTINGS_BYTES / 4);
  const integers = new Uint32Array(floats.buffer);
  let isFresh = false;
  let age = Infinity;
  let time = 0;
  return {
    // Run `step`, `shade` and `draw` only while this is true.
    get isActive() { return age < LONGEST_TIME; },

    // Call once per order to fire. If smoke was inactive, force a step on the next frame
    // to clear the old smoke before drawing. Otherwise keep the smoke already in the air.
    fire() {
      if (!this.isActive) {
        isFresh = true;
        countSteps = stepCounter(STEP, MOST_STEPS);
        grid.clearPressure();
      }
      check.reset();
      age = 0;
    },

    // Stop drawing and simulating smoke. Ignore pending results.
    // The next order to fire starts with clear air.
    clear() {
      check.reset();
      age = Infinity;
    },

    // Call once per active frame after the smoke updates, outside any GPU pass.
    // This queues a check for smoke and heat when one is due.
    look(encoder) { check.record(encoder, age); },

    // Call after submitting each frame. You can start the next frame without
    // waiting for the result. Once the checks confirm clear air, this stops
    // both the simulation and drawing.
    async rest() {
      if (await check.read()) this.clear();
    },

    // Record smoke updates for a frame lasting `dt` seconds. Pass wind along x and z in m/s.
    // Give `firingAges` in seconds since each side's last order at the end of the frame,
    // left (port) first and right (starboard) second.
    step(encoder, dt, wind, firingAges) {
      age += dt;
      const steps = countSteps(dt);
      grid.setPairs(age < HOT_TIME ? HOT_PAIRS : COLD_PAIRS);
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

    // Draw smoke after any sea mist. Pass the scene depth to `draw` as described in
    // `createOverlay` so the ship can hide smoke behind it.
    draw,
  };
}

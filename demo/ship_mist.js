// Set Wind to 0 knots and watch the ship leave a wake in the mist. Fire the cannons
// on either side to open a wide gap in the mist. Raise Wind to 6 knots to clear the view.

import { limit } from './common.js';
import { computeMaker } from './sea.js';
import { MOST_STEPS, createGasGrid, gasPass } from './gas_grid.js';
import { createOverlay } from './ship_overlay.js';
import { WINDOW_BYTES } from './ship_smoke.js';
import { stepCounter } from './volume_view.js';

// Keep the cell counts along x, y and z and the cell width in metres in sync with
// `mist_cells` and `mist_spacing` in `ship_mist.wesl`.
const CELLS = [160, 8, 160];
const SPACING = 1;

// Advance the mist in steps of 1/30 second, half as often as the faster-moving cannon smoke.
const STEP = 1 / 30;

// Use this many pairs of pressure passes per step to spread the blast through the mist.
const BLAST_PAIRS = 2;
// Seconds after the last order to fire before returning to one pair per step.
const BLAST_TIME = 4;

// Reserve this many bytes for each `MistSettings` update, including padding.
const SETTINGS_BYTES = 40;

// At or below `CALM`, mist builds to full thickness. At or above `BREEZE`, it clears.
// Between these speeds in m/s, stronger winds leave less mist.
const CALM = 0.5;
const BREEZE = 3;

// In calm weather, mist takes 20 seconds to reach full thickness from clear air.
// A steady wind of at least 3 m/s clears a full layer in 7 seconds.
const GATHER_TIME = 20;
const CLEAR_TIME = 7;

// Add these speeds in m/s along x and z so patches drift even when the wind dies.
const CREEP = [0.25, 0.15];

// Return the target thickness for a steady wind of `speed` m/s, from 0 (clear) to 1 (full).
const share = (speed) => {
  const t = limit((BREEZE - speed) / (BREEZE - CALM), 0, 1);
  return t * t * (3 - 2 * t);
};

// Pass the loaded shader modules to `createShipMist` in this order.
export const MIST_SHADERS = ['gas_passes', 'ship_mist_step', 'ship_mist_draw'];

// Create the simulation and drawing passes for the ship's mist.
// Include `scene`, `view`, `ship`, `hullWidths` and `instances` in `buffers`.
// Use the result of `createCurls` for `detail`. For `shadow`, supply the shadow map view
// followed by its comparison sampler. Use the canvas view's texture format for `format`.
export async function createShipMist(device, [passes, stepShader, drawShader], buffers, detail, shadow, format) {
  const { scene, view, ship, hullWidths, instances } = buffers;
  const mistWindow = device.createBuffer({ label: 'mist window', size: WINDOW_BYTES, usage: GPUBufferUsage.STORAGE });
  const [grid, place] = await Promise.all([
    createGasGrid(device, [passes, stepShader], {
      cells: CELLS,
      spacing: SPACING,
      stepBytes: SETTINGS_BYTES,
      pairs: 1,
      extras: { move: { 20: mistWindow }, push: { 19: hullWidths, 20: mistWindow, 21: ship } },
    }),
    computeMaker(device)(stepShader, 'place_mist'),
  ]);
  const placing = grid.settings.map((settings) => gasPass(device, place, { 0: settings, 21: ship, 22: mistWindow, 23: instances }));
  const draw = await createOverlay(device, 'ship mist', drawShader, [
    { at: 0, use: scene }, { at: 1, use: view }, { at: 2, use: ship }, { at: 10, use: grid.smooth }, { at: 11, use: grid.gas },
    { at: 13, use: detail.curls }, { at: 14, use: detail.repeating }, { at: 20, use: mistWindow },
  ], format, shadow);

  const floats = new Float32Array(SETTINGS_BYTES / 4);
  const integers = new Uint32Array(floats.buffer);
  let countSteps = stepCounter(STEP, MOST_STEPS);
  let isFresh = true;
  let time = 0;
  return {
    // `amount` ranges from 0 for clear air to 1 for full mist. `drift` gives the total
    // distance the patches have moved along x and z in metres.
    amount: 0,
    drift: [0, 0],
    draw,

    // When false, skip `step` and `draw` but keep calling `follow` as the wind changes.
    get isActive() { return this.amount > 0; },

    // Let mist gather or clear over `dt` seconds. Pass `wind` as speeds along x and z in m/s.
    follow(dt, wind) {
      const wanted = share(Math.hypot(...wind));
      this.amount += limit(wanted - this.amount, -dt / CLEAR_TIME, dt / GATHER_TIME);

      // Once the air clears, discard the wake so it won't reappear when mist returns.
      if (this.amount === 0) isFresh = true;
    },

    // Jump to the thickness for a steady `wind` in m/s along x and z. Start with no wake.
    settle(wind) {
      this.amount = share(Math.hypot(...wind));
      isFresh = true;
    },

    // Record the simulation steps for a frame of `dt` seconds. Give `wind` along x and z in m/s.
    // For `firingAges`, pass the seconds since each side's last order to fire at frame end,
    // left (port) first and right (starboard) second.
    step(encoder, dt, wind, firingAges) {
      if (isFresh) {
        grid.clearPressure();
        countSteps = stepCounter(STEP, MOST_STEPS);
      }
      const air = wind.map((speed, i) => speed + CREEP[i]);
      const steps = countSteps(dt);
      grid.setPairs(Math.min(...firingAges) < BLAST_TIME ? BLAST_PAIRS : 1);
      for (let i = 0; i < steps; i++) {
        time += STEP;
        this.drift = this.drift.map((far, axis) => far + air[axis] * STEP);
        const left = (steps - 1 - i) * STEP;
        floats.set([...air, firingAges[0] - left, firingAges[1] - left, ...this.drift, STEP, time], 0);
        integers[8] = Number(isFresh);
        isFresh = false;
        grid.writeStep(i, floats);
        encoder.setPipeline(placing[i].pipeline);
        encoder.setBindGroup(0, placing[i].group);
        encoder.dispatchWorkgroups(1);
        grid.step(encoder, i);
      }
    },
  };
}

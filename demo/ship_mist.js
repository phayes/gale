// Set the wind to zero to watch mist gather around the ship. Raise it to 3 m/s or more
// to clear the view.

import { limit } from './common.js';
import { createOverlay } from './ship_overlay.js';

// Wind speeds in m/s. The mist eventually reaches full thickness at or below `CALM`
// and clears at or above `BREEZE`. Between them, lighter winds bring thicker mist.
const CALM = 0.5;
const BREEZE = 3;

// In calm air, mist takes 20 seconds to build from clear air to full thickness.
// A steady breeze clears that much mist in 7 seconds.
const GATHER_TIME = 20;
const CLEAR_TIME = 7;

// The banks drift slowly even in still air. These speeds add to the wind along x and z in m/s.
const CREEP = [0.5, 0.3];

// Return the thickness the mist will reach if the wind stays at `speed` m/s, from 0 to 1.
const share = (speed) => {
  const t = limit((BREEZE - speed) / (BREEZE - CALM), 0, 1);
  return t * t * (3 - 2 * t);
};

// Create the sea mist and return controls to update and draw it. Use the `ship_mist_draw`
// shader and pass `scene`, `view` and `ship` in `buffers`. For `detail`, use the result of
// `createCurls`. For `shadow`, pass the shadow map view followed by its comparison sampler.
// Set `format` to the texture format of the canvas view.
export async function createShipMist(device, shader, buffers, detail, shadow, format) {
  const { scene, view, ship } = buffers;
  const { curls, repeating } = detail;
  const draw = await createOverlay(device, 'ship mist', shader, [
    { at: 0, use: scene }, { at: 1, use: view }, { at: 2, use: ship }, { at: 13, use: curls }, { at: 14, use: repeating },
  ], format, shadow);
  return {
    // Current thickness ranges from 0 for clear air to 1 for dense mist. `drift` tracks
    // how far the banks have moved along x and z in metres.
    amount: 0,
    drift: [0, 0],
    draw,

    // Skip `draw` when the air is clear.
    get isActive() { return this.amount > 0; },

    // Move the banks and adjust their thickness over `dt` seconds. Give `wind` as the
    // x and z components of wind velocity in m/s.
    step(dt, wind) {
      const wanted = share(Math.hypot(...wind));
      this.amount += limit(wanted - this.amount, -dt / CLEAR_TIME, dt / GATHER_TIME);
      this.drift = this.drift.map((far, i) => far + (wind[i] + CREEP[i]) * dt);
    },

    // Set the thickness for the current wind immediately, keeping the banks in place.
    settle(wind) { this.amount = share(Math.hypot(...wind)); },
  };
}

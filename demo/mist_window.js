// Keep the simulated region of ground mist centred around the walker.

import { computeMaker } from './sea.js';
import { STEP, createGasGrid, gasPass, runPass, volumeTexture } from './gas_grid.js';

// Byte sizes of `MistStep` and `MistView` including shader padding in `mist_scene.wesl`.
const STEP_BYTES = 160;
export const VIEW_BYTES = 144;

// Load these shaders in the order expected by `createMistWindow`.
export const WINDOW_SHADERS = ['gas_passes', 'mist_step', 'mist_light'];

// Extend the grid below the walker's ground cell to cover nearby dips in the terrain.
const CELLS_BELOW = 4;

// A shift larger than the grid marks every cell as new on startup or restart.
const FAR = 1 << 20;

// Strengthen only swirls above this many inverse seconds. This brings out the walker's wake without
// amplifying tiny ripples in calm air.
const WEAKEST_SWIRL = 1;

// Pack the layer settings in `MistLayer` field order for both simulation and drawing.
export const layerFloats = ({ density, depth, patchiness, patchSize, refill }) => [density, depth, patchiness, patchSize, refill];

// Create a moving mist grid with a lighting grid at half the resolution on each axis.
// Give the x, y and z counts in `cells` as multiples of 8 so both grids fit whole
// workgroups. Use a positive `spacing` in metres. `pairs` and `hasCoarse` choose the pressure
// passes, as in `createGasGrid`.
//
// Pass the shaders in `WINDOW_SHADERS` order and a `MistView` uniform buffer for
// lighting. Release the grid with `destroy` when finished.
export async function createMistWindow(device, [sharedShader, stepShader, lightShader], viewBuffer, { cells, spacing, pairs = 1, hasCoarse = false }) {
  const settings = { cells, spacing, stepBytes: STEP_BYTES, pairs, hasCoarse, canSharpen: true, weakestSwirl: WEAKEST_SWIRL };
  const [grid, light] = await Promise.all([
    createGasGrid(device, [sharedShader, stepShader], settings),
    computeMaker(device)(lightShader, 'light_mist'),
  ]);
  const lightCells = cells.map((n) => n / 2);
  const lightTexture = volumeTexture(device, 'light', 'rgba16float', lightCells);
  const lightView = lightTexture.createView();
  const lighting = gasPass(device, light, { 0: viewBuffer, 1: grid.smooth, 2: grid.gas, 3: lightView });
  const data = new ArrayBuffer(STEP_BYTES);
  const [floats, integers] = [new Float32Array(data), new Int32Array(data)];
  let corner = null;
  return {
    ...grid,

    // Return the grid origin in whole cells from the world origin, or `null` before
    // setup or after a restart.
    get corner() {
      return corner;
    },

    // Start the next step with undisturbed mist. Use this after changing the layer to
    // match the mist outside the grid.
    restart() {
      corner = null;
    },

    // Centre the grid horizontally on the walker and upload settings for step `index`,
    // counting from zero each frame. Supply `ground` in metres at the walker's feet.
    writeStep(index, { feet, ground, walkerRadius, walkerHeight, walkerVelocity, wind, drift, material, layer }) {
      const middle = [feet[0], ground, feet[2]].map((value) => Math.floor(value / spacing));
      const next = [middle[0] - cells[0] / 2, middle[1] - CELLS_BELOW, middle[2] - cells[2] / 2];
      integers.set([...next], 0);
      integers.set(corner ? next.map((value, i) => value - corner[i]) : [FAR, FAR, FAR], 4);
      corner = next;

      // Padding at float indices 19, 22 and 23 keeps `drift` and `material` aligned in
      // `MistStep`.
      floats[3] = STEP;
      floats[7] = spacing;
      floats.set([...wind, walkerRadius, ...feet, walkerHeight, ...walkerVelocity], 8);
      floats.set(drift, 20);
      const { ambient, gravity, weight, swirl, fade, clearing = 0, cooling } = material;
      floats.set([ambient, gravity, weight, swirl, fade, clearing, cooling], 24);
      floats.set(layerFloats(layer), 32);
      grid.writeStep(index, data);
    },
    light: lightView,

    // Compute sunlight through the mist once per frame after the last step.
    shade(encoder) {
      runPass(encoder, lighting, lightCells);
    },

    // Record either lighting or a single simulation stage for the benchmark.
    repeat(encoder, name) {
      if (name === 'light') this.shade(encoder);
      else grid.repeat(encoder, name);
    },

    destroy() {
      grid.destroy();
      lightTexture.destroy();
    },
  };
}

// Simulate and light a fixed box of smoke for the demo and benchmark.

import { computeMaker } from './sea.js';
import { STEP, createCover, createGasGrid, gasPass, runPass, volumeTexture } from './gas_grid.js';

// Byte sizes of `SmokeStep` and `SmokeView` including shader padding in
// `smoke_scene.wesl`.
const STEP_BYTES = 128;
export const VIEW_BYTES = 96;

// Load these shaders in the order expected by `createSmokeBox`.
export const BOX_SHADERS = ['gas_passes', 'smoke_step', 'smoke_light'];

// Create a smoke simulation with a lighting grid at half the resolution on each axis.
// Give the x, y and z counts in `cells` as multiples of 8 so both grids fit whole
// workgroups. Use a positive `spacing` in metres. `pairs` and `hasCoarse` choose the pressure
// passes, as in `createGasGrid`.
//
// Pass the shaders in `BOX_SHADERS` order and a `SmokeView` uniform buffer for lighting.
// Release the box with `destroy` when finished.
export async function createSmokeBox(device, [sharedShader, stepShader, lightShader], viewBuffer, { cells, spacing, pairs = 1, hasCoarse = false }) {
  const settings = { cells, spacing, stepBytes: STEP_BYTES, pairs, hasCoarse };
  const [grid, light] = await Promise.all([
    createGasGrid(device, [sharedShader, stepShader], settings),
    computeMaker(device)(lightShader, 'light_smoke'),
  ]);
  const cover = await createCover(device, sharedShader, grid);
  const lightCells = cells.map((n) => n / 2);
  const lightTexture = volumeTexture(device, 'light', 'rgba16float', lightCells);
  const lightView = lightTexture.createView();
  const lighting = gasPass(device, light, { 0: viewBuffer, 1: grid.smooth, 2: grid.gas, 3: lightView });

  // Centre the box on x and z. Place the first inner row at ground level with one row of
  // outside air beneath it.
  const size = cells.map((n) => n * spacing);
  const origin = [-size[0] / 2, -1.5 * spacing, -size[2] / 2];
  const floats = new Float32Array(STEP_BYTES / 4);
  return {
    ...grid,
    size,
    origin,
    light: lightView,
    cover: cover.cover,

    // Upload settings for step `index`, counting from zero each frame. Padding at float
    // indices 22 and 23 aligns `material` at byte 96 in `SmokeStep`.
    writeStep(index, { ball, ballRadius, ballVelocity, wind, time, source, sourceRadius, smoke, heating, material }) {
      floats.set([...ball, ballRadius, ...ballVelocity, STEP, ...origin, spacing, ...wind, time], 0);
      floats.set([...source, sourceRadius, smoke, heating], 16);
      const { ambient, gravity, weight, swirl, fade, clearing = 0, cooling } = material;
      floats.set([ambient, gravity, weight, swirl, fade, clearing, cooling], 24);
      grid.writeStep(index, floats);
    },

    // Find where there is smoke and recompute its light and shadows once per frame, after the last
    // step. Pass the scale of the fine curls as `curls`.
    shade(encoder, curls = 0.6) {
      cover.record(encoder, curls);
      runPass(encoder, lighting, lightCells);
    },

    // Time lighting separately from the simulation stages provided by `createGasGrid`.
    repeat(encoder, name) {
      if (name === 'light') this.shade(encoder);
      else grid.repeat(encoder, name);
    },

    destroy() {
      [grid, cover, lightTexture].forEach((resource) => resource.destroy());
    },
  };
}

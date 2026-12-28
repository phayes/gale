// Run the fire demo and benchmark in a fixed box of gas. The fire lights the smoke as it
// burns.

import { computeMaker } from './sea.js';
import { STEP, createCover, createGasGrid, gasPass, runPass, volumeTexture } from './gas_grid.js';

// Allow 192 bytes for `FireSettings` in `fire_scene.wesl`, including padding.
const STEP_BYTES = 192;

// Use the same number of lamps along each axis as `lamp_counts` in `fire_scene.wesl`.
// Reserve 32 bytes per `Lamp`.
const LAMP_COUNTS = [4, 6, 4];
const LAMP_BYTES = 32;

// Texels along each side of the texture with the light on the ground. Use a multiple of 8.
const GROUND_SIDE = 128;

// Pass the loaded shaders to `createFireBox` in this order.
export const FIRE_SHADERS = ['gas_passes', 'fire_step', 'fire_light'];

// Create a box of burning gas. The lighting grid has half as many cells along each axis
// as the gas grid. Set the x, y and z counts in `cells` to multiples of 8 so both grids
// fit whole workgroups. Give the cell width `spacing` in metres, greater than zero.
//
// `pairs` and `hasCoarse` choose the pressure passes, as in `createGasGrid`. Expanding gas needs
// more of them than smoke. Pass the shaders in `FIRE_SHADERS` order and a `SmokeView` uniform buffer for
// lighting. Call `destroy` to release the box when done.
export async function createFireBox(device, [sharedShader, stepShader, lightShader], viewBuffer, { cells, spacing, pairs = 2, hasCoarse = true }) {
  const compute = computeMaker(device);
  const [grid, gather, light, lightGround] = await Promise.all([
    createGasGrid(device, [sharedShader, stepShader], { cells, spacing, stepBytes: STEP_BYTES, pairs, hasCoarse }),
    ...['gather', 'light_fire', 'light_ground'].map((entry) => compute(lightShader, entry)),
  ]);
  const cover = await createCover(device, sharedShader, grid);
  const lightCells = cells.map((n) => n / 2);
  const lightTexture = volumeTexture(device, 'light', 'rgba16float', lightCells);
  const lightView = lightTexture.createView();
  const lamps = device.createBuffer({
    label: 'lamps', size: LAMP_BYTES * LAMP_COUNTS.reduce((a, b) => a * b), usage: GPUBufferUsage.STORAGE,
  });
  const gathering = gasPass(device, gather, { 0: viewBuffer, 1: grid.smooth, 2: grid.gas, 4: lamps });
  const lighting = gasPass(device, light, { 0: viewBuffer, 1: grid.smooth, 2: grid.gas, 3: lightView, 5: lamps });
  const groundTexture = device.createTexture({
    label: 'ground light',
    size: [GROUND_SIDE, GROUND_SIDE],
    format: 'rgba16float',
    usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
  });
  const groundLight = groundTexture.createView();
  const groundGroups = [GROUND_SIDE / 8, GROUND_SIDE / 8];
  const lightingGround = { ...gasPass(device, lightGround, { 5: lamps, 6: groundLight }), groups: groundGroups };

  // Centre the box at x = 0 and z = 0. The first inner row sits at ground level, with one
  // row of outside air below it.
  const size = cells.map((n) => n * spacing);
  const origin = [-size[0] / 2, -1.5 * spacing, -size[2] / 2];
  const floats = new Float32Array(STEP_BYTES / 4);
  return {
    ...grid,
    size,
    origin,
    light: lightView,
    lamps,
    groundLight,
    cover: cover.cover,

    // Write the settings for step `index`, starting at zero each frame. With padding,
    // `material` starts at byte 96 and `fire` at byte 160.
    writeStep(index, { ball, ballRadius, ballVelocity, wind, time, source, sourceRadius, heating, material, puff, puffRadius, fuel, usedAir, fire }) {
      floats.set([...ball, ballRadius, ...ballVelocity, STEP, ...origin, spacing, ...wind, time], 0);
      floats.set([...source, sourceRadius, 0, heating], 16);
      const { ambient, gravity, weight, swirl, fade, clearing = 0, cooling } = material;
      floats.set([ambient, gravity, weight, swirl, fade, clearing, cooling], 24);
      floats.set([...puff, puffRadius, fuel, usedAir], 32);
      floats.set([fire.ignition, fire.burnRate, fire.heat, fire.soot, fire.cooling], 40);
      grid.writeStep(index, floats);
    },

    // Find where there is gas, then update the lamps and their light once per frame, after the
    // last step. Pass the scale of the fine curls as `curls`.
    shade(encoder, curls = 1) {
      cover.record(encoder, curls);
      encoder.setPipeline(gathering.pipeline);
      encoder.setBindGroup(0, gathering.group);
      encoder.dispatchWorkgroups(...LAMP_COUNTS);
      runPass(encoder, lightingGround);
      runPass(encoder, lighting, lightCells);
    },

    // Use `light` to time lighting on its own. Other names select stages from
    // `createGasGrid`.
    repeat(encoder, name) {
      if (name === 'light') this.shade(encoder);
      else grid.repeat(encoder, name);
    },

    destroy() {
      grid.destroy();
      [cover, lightTexture, groundTexture, lamps].forEach((resource) => resource.destroy());
    },
  };
}

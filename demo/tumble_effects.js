// Configure grass, leaves and smoke the same way in the tumble demo and its benchmark.

import { SCRATCH_FEATURE } from './common.js';
import { STEP, createGasGrid } from './gas_grid.js';
import { bindGroup, computeMaker } from './sea.js';

// Buffer sizes in bytes for one blade, one leaf and each `tumble_` shader settings block.
export const BLADE_BYTES = 16;
export const LEAF_BYTES = 48;
export const STEP_BYTES = 96;
const SMOKE_BYTES = 64;

// Smoke grid dimensions in cells and cell width in metres. Keep both in sync with
// `tumble_scene.wesl`.
export const CELLS = [48, 48, 48];
const SPACING = 0.1;

// Distance in metres over which the wind pattern repeats.
export const WIND_PERIOD = 40;

// Number of words in the grid of nearby shapes. Match `solid_grid` in `tumble_solids.wesl`,
// which has two words per cell.
const GRID_WORDS = 22 * 11 * 22 * 2;

// Return whether the browser can pass storage buffer pointers to functions.
export function canPassBuffers() {
  return navigator.gpu.wgslLanguageFeatures?.has(SCRATCH_FEATURE) ?? false;
}

// Choose a `tumble_` shader that this browser supports. Pass true to force the version that
// loops over shapes without passing a storage buffer pointer.
export function reactiveShader(name, useOwnLoop = false) {
  return useOwnLoop || !canPassBuffers() ? `${name}_own_loop` : name;
}

// Pack one grass and leaf update as `TumbleStep`. Give `dt` in seconds and set `frame` to
// the number of previous updates. Supply wind `velocity` in metres per second and the wind
// pattern's displacement in metres as `drift`.
export function stepSettings({ dt, frame, velocity, drift }) {
  const data = new ArrayBuffer(STEP_BYTES);
  const floats = new Float32Array(data);
  const integers = new Uint32Array(data);
  const speed = Math.hypot(...velocity);
  floats[0] = dt;
  integers[1] = frame;
  floats.set([...velocity, 0.6 * speed], 4);
  floats.set([...drift, 0.25 * speed], 8);
  floats.set([WIND_PERIOD, WIND_PERIOD, WIND_PERIOD], 12);
  integers.set([8, 8, 8], 16);
  integers.set([24, 24, 24], 20);
  return data;
}

// Pack one smoke update as `TumbleSmoke`. Give wind `velocity` in metres per second and
// elapsed simulation `time` in seconds. Set `secondsAgo` to the seconds left in the frame
// after this step.
export function smokeSettings({ velocity, time, secondsAgo }) {
  // Match the field order in `GasMaterial` for air temperature, gravity, weight, swirl,
  // fade, clearing and cooling.
  const material = [290, 9.8, 0.2, 3, 0.12, 0.005, 0.4];
  return new Float32Array([...velocity, STEP, time, secondsAgo, 0, 0, ...material, 0]);
}

// Prepare the pass that notes which shapes are near each part of the scene. Record it once per
// frame, before the effects and after uploading `solids`. Bind `uses` in every effect that
// looks up shapes, alongside its own resources. Without a `shader`, effects check every shape
// and `record` does nothing.
export async function createShapeLookup(device, shader, solids) {
  if (!shader) return { uses: { 21: solids }, record() {} };
  const near = device.createBuffer({ label: 'near solids', size: 4 * GRID_WORDS, usage: GPUBufferUsage.STORAGE });
  const pipeline = await computeMaker(device)(shader, 'note_solids');
  const group = bindGroup(device, pipeline.getBindGroupLayout(0), [{ at: 0, use: near }, { at: 21, use: solids }]);
  return {
    uses: { 21: solids, 22: near },
    record(pass) {
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(Math.ceil(GRID_WORDS / 64));
    },
  };
}

// Create the smoke grid with the `gas_passes` and `tumble_smoke_step` shaders. Supply the
// `uses` of the shape lookup so moving objects can push the air.
export function createTumbleSmoke(device, shaders, uses) {
  return createGasGrid(device, shaders, {
    cells: CELLS, spacing: SPACING, stepBytes: SMOKE_BYTES, pairs: 1, extras: { push: uses },
  });
}

// Share settings for the grass, leaves and smoke between the tumble demo and the benchmark.

import { SCRATCH_FEATURE } from './common.js';
import { STEP, createGasGrid } from './gas_grid.js';

// Sizes in bytes of one blade, one leaf and the uniform structs in the `tumble_` shaders.
export const BLADE_BYTES = 16;
export const LEAF_BYTES = 48;
export const STEP_BYTES = 96;
const SMOKE_BYTES = 64;

// Smoke cells along each axis and their width in metres. Match `tumble_scene.wesl`.
export const CELLS = [48, 48, 48];
const SPACING = 0.1;

// Distance in metres over which the wind pattern repeats.
export const WIND_PERIOD = 40;

// Return the name of the version of a `tumble_` shader that suits this browser. Pass true to
// always use the version that searches the shapes with its own loop.
export function reactiveShader(name, useOwnLoop = false) {
  const canPassBuffers = navigator.gpu.wgslLanguageFeatures?.has(SCRATCH_FEATURE);
  return useOwnLoop || !canPassBuffers ? `${name}_own_loop` : name;
}

// Return one update's settings for the grass and leaves, laid out as `TumbleStep`. Give `dt`
// in seconds, the number of earlier updates in `frame`, the wind's `velocity` in metres per
// second and how far it has carried its pattern in `drift`.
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

// Return the settings for one step of the smoke, laid out as `TumbleSmoke`. Give the wind's
// `velocity` in metres per second, the simulated `time` in seconds and the time from the end
// of this step to the end of the frame in `secondsAgo`.
export function smokeSettings({ velocity, time, secondsAgo }) {
  // Air temperature, gravity, weight, swirl, fade, clearing and cooling, as in `GasMaterial`.
  const material = [290, 9.8, 0.2, 3, 0.12, 0.005, 0.4];
  return new Float32Array([...velocity, STEP, time, secondsAgo, 0, 0, ...material, 0]);
}

// Create the smoke grid. Pass the `gas_passes` and `tumble_smoke_step` shaders and the buffer
// that holds the list of shapes.
export function createTumbleSmoke(device, shaders, solids) {
  return createGasGrid(device, shaders, {
    cells: CELLS, spacing: SPACING, stepBytes: SMOKE_BYTES, sweeps: 8, relaxation: 1.7, extras: { push: { 21: solids } },
  });
}

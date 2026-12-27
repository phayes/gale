// Advance smoke and mist on a 3D grid and measure how well the air flow balances.

import { bindGroup, computeMaker } from './sea.js';

// Each step lasts `STEP` seconds. Cap each frame at `MOST_STEPS` updates.
export const STEP = 1 / 60;
export const MOST_STEPS = 2;

// Resolution of the repeating curl texture along each axis.
const CURLS_SIDE = 64;

// Run these stages in order so each uses the results of the preceding stages.
const STAGES = ['move', 'sharpen', 'spin', 'push', 'measure', 'relax', 'release'];

// A workgroup writes four texels along each of the three axes.
const GROUP = 4;

const LINEAR = { magFilter: 'linear', minFilter: 'linear' };
const VOLUME_USAGE = GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING;

// Allocate a 3D texture that shaders can write and sample, with one texel per cell.
export function volumeTexture(device, label, format, size, extraUsage = 0) {
  return device.createTexture({ label, size, dimension: '3d', format, usage: VOLUME_USAGE | extraUsage });
}

// Pair a pipeline with its resources. Key `uses` by binding number in group 0.
export function gasPass(device, pipeline, uses) {
  const resources = Object.entries(uses).map(([at, use]) => ({ at: Number(at), use }));
  return { pipeline, group: bindGroup(device, pipeline.getBindGroupLayout(0), resources) };
}

// Record a pass over the x, y and z counts in `size`. Use multiples of four.
export function runPass(encoder, { pipeline, group }, size) {
  encoder.setPipeline(pipeline);
  encoder.setBindGroup(0, group);
  encoder.dispatchWorkgroups(...size.map((n) => n / GROUP));
}

// Create a grid for smoke or mist. Give the x, y and z counts in `cells` as multiples of
// 4 and a positive cell width `spacing` in metres. Each of the `sweeps` pressure updates
// visits even cells then odd cells. `relaxation` scales each correction.
//
// Supply `gas_passes` first, followed by a shader with `move_gas` and `push_gas` using
// the bindings in `smoke_step`. Set `stepBytes` to the size of that shader's step
// uniform buffer in bytes. Call `destroy` to release the grid when finished.
//
// Set `canSharpen` to true to prepare optional sharpening passes. The step shader
// must provide both `sharpen_air` and `sharpen_gas`. Sharpening stays off until
// you enable it with `setSharpness`.
//
// Supply extra bindings for `move_gas` in `extras.move` and for `push_gas` in `extras.push`.
// Use binding numbers as keys. For example, `extras.move = { 20: smokeWindow }` binds the
// smoke window at binding 20 for `move_gas`.
export async function createGasGrid(device, [sharedShader, stepShader], { cells, spacing, stepBytes, sweeps, relaxation, canSharpen = false, extras = {} }) {
  const compute = computeMaker(device);
  const shared = (entry, parity = 0) => compute(sharedShader, entry, 'auto', { spacing, relaxation, parity });
  const [move, spin, push, measure, relaxEven, relaxOdd, release, sharpenAir, sharpenGas] = await Promise.all([
    compute(stepShader, 'move_gas'),
    shared('measure_spin'),
    compute(stepShader, 'push_gas'),
    shared('measure_outflow'),
    shared('relax', 0),
    shared('relax', 1),
    shared('release'),
    ...(canSharpen ? ['sharpen_air', 'sharpen_gas'].map((entry) => compute(stepShader, entry)) : []),
  ]);

  const volume = (label, format, extra) => volumeTexture(device, label, format, cells, extra);
  const velocityTextures = [0, 1].map((i) => volume(`velocity ${i}`, 'rgba16float'));
  const gasTextures = [0, 1].map((i) => volume(`gas ${i}`, 'rgba16float'));
  const spinTexture = volume('spin', 'rgba16float');
  const wallsTexture = volume('walls', 'rgba16float');
  const pressureTexture = volume('pressure', 'r32float', GPUTextureUsage.COPY_DST);

  // Compare net flow before and after pressure correction for the on-screen report.
  const outflowTexture = volume('outflow', 'r32float', GPUTextureUsage.COPY_SRC);
  const leftTexture = volume('outflow left', 'r32float', GPUTextureUsage.COPY_SRC);
  const textures = [
    ...velocityTextures, ...gasTextures, spinTexture, wallsTexture, pressureTexture, outflowTexture, leftTexture,
    ...(canSharpen ? ['sharp velocity', 'sharp gas'].map((label) => volume(label, 'rgba16float')) : []),
  ];
  const smooth = device.createSampler(LINEAR);

  // Separate buffers let the object move between two steps in the same frame.
  const stepBuffers = Array.from({ length: MOST_STEPS }, (_, i) => device.createBuffer({
    label: `gas step ${i}`, size: stepBytes, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  }));

  const [vel0, vel1, gas0, gas1, spins, walls, pressure, outflow, left, sharpAir, sharpGas] = textures.map((texture) => texture.createView());
  const velocity = [vel0, vel1];
  const pass = (pipeline, uses) => gasPass(device, pipeline, uses);

  // Each step swaps velocity textures and leaves the gas in `gas0` for drawing.
  // Prepare passes for either starting texture. When enabled, sharpened air
  // feeds both `spin` and `push`, and sharpened gas feeds `push`.
  const passesWith = ({ air: isAirSharp, gas: isGasSharp }) => stepBuffers.map((settings) => [0, 1].map((now) => {
    const [old, next] = [velocity[now], velocity[1 - now]];
    const air = isAirSharp ? sharpAir : next;
    const gas = isGasSharp ? sharpGas : gas1;
    const relax = [relaxEven, relaxOdd].map((pipeline) => pass(pipeline, { 5: walls, 6: outflow, 13: pressure }));
    return {
      move: [pass(move, { 0: settings, 1: smooth, 2: old, 3: gas0, 8: next, 9: gas1, ...extras.move })],
      sharpen: [
        ...(isAirSharp ? [pass(sharpenAir, { 0: settings, 1: smooth, 2: old, 5: next, 8: sharpAir })] : []),
        ...(isGasSharp ? [pass(sharpenGas, { 0: settings, 1: smooth, 2: old, 3: gas0, 5: gas1, 9: sharpGas })] : []),
      ],
      spin: [pass(spin, { 1: smooth, 2: air, 11: spins })],
      push: [pass(push, { 0: settings, 2: air, 3: gas, 4: spins, 8: old, 9: gas0, 10: walls, ...extras.push })],
      measure: [pass(measure, { 2: old, 5: walls, 12: outflow })],
      relax: Array.from({ length: sweeps }, () => relax).flat(),
      release: [pass(release, { 2: old, 5: walls, 7: pressure, 8: next })],
    };
  }));
  let passes = passesWith({ air: false, gas: false });
  let activeSweeps = sweeps;
  const check = velocity.map((now) => pass(measure, { 2: now, 5: walls, 12: left }));
  let now = 0;

  return {
    cells,
    spacing,
    gas: gas0,
    smooth,

    // Bind `settings[i]` to read the uniform data from `writeStep(i, data)` for step `i`
    // of this frame. Step numbers start at zero.
    settings: stepBuffers,

    // Upload settings for one step. Number steps from zero within each frame.
    writeStep(index, data) {
      device.queue.writeBuffer(stepBuffers[index], 0, data);
    },

    // Reset pressure to zero before the next step if you replace all the air in the grid.
    clearPressure() {
      const [width, height, depth] = cells;
      const layout = { bytesPerRow: 4 * width, rowsPerImage: height };
      device.queue.writeTexture({ texture: pressureTexture }, new Float32Array(width * height * depth), layout, cells);
    },

    // With `canSharpen` enabled, pass `{ air: true, gas: false }` to preserve curls
    // without sharpening the gas. Set either flag independently. Each call replaces
    // both settings for subsequent steps, with omitted flags off.
    setSharpness(chosen) {
      passes = passesWith(chosen);
    },

    // Set the number of pressure updates per step. Pass an integer from 1 through
    // the original `sweeps` value. Fewer updates save time but can leave more
    // air flowing into a cell than out of it, or vice versa.
    setSweeps(count) {
      activeSweeps = count;
    },

    // Record all passes for the step saved at `index`.
    step(encoder, index = 0) {
      const { relax, ...others } = passes[index][now];
      const lists = { ...others, relax: relax.slice(0, 2 * activeSweeps) };
      for (const name of STAGES) lists[name].forEach((one) => runPass(encoder, one, cells));
      now = 1 - now;
    },

    // Record a single stage for timing with the settings in slot 0. The stage writes its
    // outputs but leaves the velocity selection unchanged. `relax` runs every pressure
    // sweep.
    repeat(encoder, name) {
      passes[0][now][name].forEach((one) => runPass(encoder, one, cells));
    },

    // Record a fresh outflow measurement after correcting the air speeds.
    measureLeft(encoder) {
      runPass(encoder, check[now], cells);
    },
    outflowTexture,
    leftTexture,

    destroy() {
      [...textures, ...stepBuffers].forEach((resource) => resource.destroy());
    },
  };
}

// Run `bake_curls` once to prepare fine detail for drawing. Use the returned `repeating`
// sampler with `curls` so the pattern tiles seamlessly.
export async function createCurls(device, shader) {
  const pipeline = await computeMaker(device)(shader, 'bake_curls');
  const size = [CURLS_SIDE, CURLS_SIDE, CURLS_SIDE];
  const texture = volumeTexture(device, 'curls', 'rgba16float', size);
  const curls = texture.createView();

  const encoder = device.createCommandEncoder();
  const baking = encoder.beginComputePass();
  runPass(baking, gasPass(device, pipeline, { 0: curls }), size);
  baking.end();
  device.queue.submit([encoder.finish()]);

  const repeating = device.createSampler({ ...LINEAR, addressModeU: 'repeat', addressModeV: 'repeat', addressModeW: 'repeat' });
  return { curls, repeating };
}

// Return a function that checks flow balance at most once per second. Pass it the
// encoder after recording the frame's steps. If it returns a callback, run that after
// submission.
//
// `#left` shows the percentage of the original imbalance remaining after correction.
// `#worst` shows the largest remaining imbalance per step as a percentage of one cell's
// volume.
export function flowReport(device, grid) {
  const reader = new OutflowReader(device, grid.cells);
  let last = -Infinity;
  const show = async () => {
    const { before, after } = await reader.read();
    document.querySelector('#left').textContent = before.average > 0 ? `${((100 * after.average) / before.average).toFixed(0)}%` : '–';
    document.querySelector('#worst').textContent = `${(100 * after.worst * STEP).toFixed(1)}%`;
  };
  return (encoder) => {
    // Skip this reading if a previous copy is still in progress or less than a second
    // has elapsed.
    const now = performance.now();
    if (!reader.idle || now - last < 1000) return null;
    last = now;
    const checking = encoder.beginComputePass();
    grid.measureLeft(checking);
    checking.end();
    reader.copy(encoder, grid);
    return show;
  };
}

// Read the difference between outgoing and incoming air before and after correction.
// Fast air can still give zero if equal amounts enter and leave.
class OutflowReader {
  constructor(device, cells) {
    const [width, height, depth] = cells;
    this.size = cells;

    // Round each row of 4-byte samples up to a multiple of 256 bytes for WebGPU copies.
    this.rowBytes = Math.ceil((4 * width) / 256) * 256;
    this.bytes = this.rowBytes * height * depth;
    this.buffer = device.createBuffer({ size: 2 * this.bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    this.idle = true;
  }

  copy(encoder, grid) {
    [grid.outflowTexture, grid.leftTexture].forEach((texture, i) => {
      encoder.copyTextureToBuffer(
        { texture },
        { buffer: this.buffer, offset: i * this.bytes, bytesPerRow: this.rowBytes, rowsPerImage: this.size[1] },
        this.size,
      );
    });
  }

  // Return the largest absolute imbalance and the root mean square across cells
  // (`average`) before and after correction. Both use cell volumes per second.
  async read() {
    this.idle = false;
    try {
      await this.buffer.mapAsync(GPUMapMode.READ);
      const values = new Float32Array(this.buffer.getMappedRange());
      const results = [0, 1].map((i) => {
        const part = values.subarray((i * this.bytes) / 4, ((i + 1) * this.bytes) / 4);
        let worst = 0;
        let sum = 0;
        for (const value of part) {
          worst = Math.max(worst, Math.abs(value));
          sum += value * value;
        }
        return { worst, average: Math.sqrt(sum / (this.size[0] * this.size[1] * this.size[2])) };
      });
      this.buffer.unmap();
      return { before: results[0], after: results[1] };
    } finally {
      this.idle = true;
    }
  }
}

// Advance smoke and mist on a 3D grid and measure how well the air flow balances.

import { bindGroup, computeMaker } from './sea.js';

// Each step lasts `STEP` seconds. Cap each frame at `MOST_STEPS` updates.
export const STEP = 1 / 60;
export const MOST_STEPS = 2;

// Resolution of the repeating curl texture along each axis.
const CURLS_SIDE = 64;

// Run these stages in order so each uses the results of the preceding stages.
const STAGES = ['move', 'sharpen', 'spin', 'push', 'measure', 'relax', 'release'];

// Unless a pass sets its own workgroup counts, a workgroup writes four texels along each of the
// three axes.
const GROUP = 4;

// Cells along each side of a block in the pressure passes, and fine cells along each side of a
// coarse cell. Match `block` and `coarse_width` in `gas_passes.wesl`.
const BLOCK = 8;
const COARSE_WIDTH = 4;

// Cells along each side of a block in the map of where there is gas. Match `cover_width` in
// `gas_passes.wesl`.
const COVER_WIDTH = 4;

// Choices for how many extra cells to search around each of those blocks, in increasing order.
const COVER_MARGINS = [0, 1, 2, 4, 6];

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

// Record a pass over the x, y and z counts in `size`. Use multiples of four. A pass with its own
// workgroup counts in `groups` ignores `size`.
export function runPass(encoder, { pipeline, group, groups }, size) {
  encoder.setPipeline(pipeline);
  encoder.setBindGroup(0, group);
  encoder.dispatchWorkgroups(...(groups ?? size.map((n) => n / GROUP)));
}

// Create a grid for smoke or mist. Give the x, y and z counts in `cells` as multiples of
// 4 and a positive cell width `spacing` in metres.
//
// Each step balances the flow with `pairs` pairs of pressure passes. Start with 1 for a low layer
// of mist and 2 for smoke. Set `hasCoarse` to true for gas that expands quickly, such as fire, and
// for grids with more than about 100 cells along an axis. It makes each pair slower but carries
// pressure much further.
//
// Supply `gas_passes` first, followed by a shader with `move_gas` and `push_gas` using
// the bindings in `smoke_step`. Set `stepBytes` to the size of that shader's step
// uniform buffer in bytes. Call `destroy` to release the grid when finished.
//
// Set `canSharpen` to true to prepare optional sharpening passes. The step shader
// must provide both `sharpen_air` and `sharpen_gas`. Sharpening stays off until
// you enable it with `setSharpness`.
//
// Swirls weaker than `weakestSwirl` inverse seconds are not strengthened. Zero suits gas that never
// calms down.
//
// Supply extra bindings for `move_gas` in `extras.move` and for `push_gas` in `extras.push`.
// Use binding numbers as keys. For example, `extras.move = { 20: smokeWindow }` binds the
// smoke window at binding 20 for `move_gas`.
export async function createGasGrid(device, [sharedShader, stepShader], { cells, spacing, stepBytes, pairs, hasCoarse = false, canSharpen = false, weakestSwirl = 0, extras = {} }) {
  const compute = computeMaker(device);
  const shared = (entry, constants = {}) => compute(sharedShader, entry, 'auto', { spacing, ...constants });
  const [move, spin, swirl, push, measure, release, sharpenAir, sharpenGas] = await Promise.all([
    compute(stepShader, 'move_gas'),
    shared('measure_spin'),
    shared('measure_swirl', { weakest_swirl: weakestSwirl }),
    compute(stepShader, 'push_gas'),
    shared('measure_outflow'),
    shared('release'),
    ...(canSharpen ? ['sharpen_air', 'sharpen_gas'].map((entry) => compute(stepShader, entry)) : []),
  ]);

  const volume = (label, format, extra) => volumeTexture(device, label, format, cells, extra);
  const velocityTextures = [0, 1].map((i) => volume(`velocity ${i}`, 'rgba16float'));
  const gasTextures = [0, 1].map((i) => volume(`gas ${i}`, 'rgba16float'));
  const spinTexture = volume('spin', 'rgba16float');
  const swirlTexture = volume('swirl', 'rgba16float');
  const wallsTexture = volume('walls', 'rgba16float');
  const pressureTexture = volume('pressure', 'r32float', GPUTextureUsage.COPY_DST);

  // Compare net flow before and after pressure correction for the on-screen report.
  const outflowTexture = volume('outflow', 'r32float', GPUTextureUsage.COPY_SRC);
  const leftTexture = volume('outflow left', 'r32float', GPUTextureUsage.COPY_SRC);
  const textures = [
    ...velocityTextures, ...gasTextures, spinTexture, swirlTexture, wallsTexture, pressureTexture, outflowTexture, leftTexture,
    ...(canSharpen ? ['sharp velocity', 'sharp gas'].map((label) => volume(label, 'rgba16float')) : []),
  ];
  const smooth = device.createSampler(LINEAR);

  // Separate buffers let the object move between two steps in the same frame.
  const stepBuffers = Array.from({ length: MOST_STEPS }, (_, i) => device.createBuffer({
    label: `gas step ${i}`, size: stepBytes, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  }));

  const [vel0, vel1, gas0, gas1, spins, swirls, walls, pressure, outflow, left, sharpAir, sharpGas] = textures.map((texture) => texture.createView());
  const velocity = [vel0, vel1];
  const pass = (pipeline, uses) => gasPass(device, pipeline, uses);
  const balance = await createBalance(device, sharedShader, { cells, spacing, hasCoarse }, { walls, outflow, pressure });

  // Each step swaps velocity textures and leaves the gas in `gas0` for drawing.
  // Prepare passes for either starting texture. When enabled, sharpened air
  // feeds both `spin` and `push`, and sharpened gas feeds `push`.
  const passesWith = ({ air: isAirSharp, gas: isGasSharp }) => stepBuffers.map((settings) => [0, 1].map((now) => {
    const [old, next] = [velocity[now], velocity[1 - now]];
    const air = isAirSharp ? sharpAir : next;
    const gas = isGasSharp ? sharpGas : gas1;
    return {
      move: [pass(move, { 0: settings, 1: smooth, 2: old, 3: gas0, 8: next, 9: gas1, ...extras.move })],
      sharpen: [
        ...(isAirSharp ? [pass(sharpenAir, { 0: settings, 1: smooth, 2: old, 5: next, 8: sharpAir })] : []),
        ...(isGasSharp ? [pass(sharpenGas, { 0: settings, 1: smooth, 2: old, 3: gas0, 5: gas1, 9: sharpGas })] : []),
      ],
      spin: [pass(spin, { 1: smooth, 2: air, 11: spins }), pass(swirl, { 4: spins, 15: swirls })],
      push: [pass(push, { 0: settings, 2: air, 3: gas, 4: swirls, 8: old, 9: gas0, 10: walls, ...extras.push })],
      measure: [pass(measure, { 2: old, 5: walls, 12: outflow })],
      relax: balance.passes,
      release: [pass(release, { 2: old, 5: walls, 7: pressure, 8: next })],
    };
  }));
  let passes = passesWith({ air: false, gas: false });
  let activePairs = pairs;
  const check = velocity.map((now) => pass(measure, { 2: now, 5: walls, 12: left }));
  let now = 0;
  const record = (encoder, name, index) => {
    for (let i = 0; i < (name === 'relax' ? activePairs : 1); i++) {
      passes[index][now][name].forEach((one) => runPass(encoder, one, cells));
    }
  };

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

    // Set the number of pairs of pressure passes per step, starting from 1. Fewer pairs save time
    // but can leave more air flowing into a cell than out of it, or vice versa.
    setPairs(count) {
      activePairs = count;
    },

    // Record all passes for the step saved at `index`.
    step(encoder, index = 0) {
      for (const name of STAGES) record(encoder, name, index);
      now = 1 - now;
    },

    // Record a single stage for timing with the settings in slot 0. The stage writes its
    // outputs but leaves the velocity selection unchanged.
    repeat(encoder, name) {
      record(encoder, name, 0);
    },

    // Record a fresh outflow measurement after correcting the air speeds.
    measureLeft(encoder) {
      runPass(encoder, check[now], cells);
    },
    outflowTexture,
    leftTexture,

    destroy() {
      [...textures, ...stepBuffers, balance].forEach((resource) => resource.destroy());
    },
  };
}

// Prepare a small map of where the grid holds gas, so that drawing can skip the rest. Bind `cover`
// in the drawing shader and call `record` once per frame after the last step. Pass `gas_passes` as
// `shader` and a grid from `createGasGrid`. Set `leastGas` to the lowest density you draw.
export async function createCover(device, shader, { cells, gas, smooth }, leastGas = 0.002) {
  const size = cells.map((n) => n / COVER_WIDTH);
  const texture = volumeTexture(device, 'cover', 'rgba8unorm', size);
  const cover = texture.createView();
  const groups = size.map((n) => Math.ceil(n / GROUP));
  const passes = await Promise.all(COVER_MARGINS.map(async (margin) => {
    const pipeline = await computeMaker(device)(shader, 'cover_gas', 'auto', { cover_margin: margin, least_gas: leastGas });
    return { ...gasPass(device, pipeline, { 1: smooth, 3: gas, 10: cover }), groups };
  }));
  return {
    cover,

    // Set `curls` to the scale of the fine curls in cell widths. They move the gas by up to 2.5
    // times that along each axis, apart from rare longer jumps. The map finds gas up to 1.5 cells
    // away on its own.
    record(encoder, curls = 0) {
      const margin = COVER_MARGINS.findIndex((cellsAway) => cellsAway >= 2.5 * curls - 1.5);
      runPass(encoder, passes.at(margin));
    },
    destroy: () => texture.destroy(),
  };
}

// Prepare one pair of pressure passes that reads and writes `pressure`, using the shader entries
// described in `gas_passes.wesl`. Repeat `passes` for a smaller error.
async function createBalance(device, shader, { cells, spacing, hasCoarse }, { walls, outflow, pressure }) {
  const compute = computeMaker(device);
  const make = (entry, constants) => Promise.all([0, BLOCK / 2].map((shift) => compute(shader, entry, 'auto', { shift, ...constants })));
  const textures = [];
  const volume = (label, format, size) => {
    textures.push(volumeTexture(device, label, format, size));
    return textures.at(-1).createView();
  };
  const pass = (pipeline, uses, groups) => ({ ...gasPass(device, pipeline, uses), groups });
  const blocks = (size, shift) => size.map((n) => Math.ceil((n + shift) / BLOCK));

  // Read one texture while writing the other. Two passes bring the result back to `pressure`.
  const between = volume('pressure between passes', 'r32float', cells);
  const relax = await make('relax_blocks', { spacing });
  const fine = [{ 5: walls, 6: outflow, 7: pressure, 13: between }, { 5: walls, 6: outflow, 7: between, 13: pressure }];
  const second = pass(relax[1], fine[1], blocks(cells, BLOCK / 2));
  const destroy = () => textures.forEach((texture) => texture.destroy());
  if (!hasCoarse) return { passes: [pass(relax[0], fine[0], blocks(cells, 0)), second], destroy };

  // Solve the coarse grid with two passes of its own, then add its pressure in the first pass.
  const [gather, [correct], relaxCoarse] = await Promise.all([
    compute(shader, 'gather_error', 'auto', { spacing }),
    make('correct_blocks', { spacing }),
    make('relax_coarse', { spacing: COARSE_WIDTH * spacing, sweeps: 8 }),
  ]);
  const size = cells.map((n) => n / COARSE_WIDTH + 1);
  const [coarseWalls, error] = [volume('coarse walls', 'rgba16float', size), volume('coarse outflow', 'r32float', size)];
  const coarse = [0, 1].map((i) => volume(`coarse pressure ${i}`, 'r32float', size));
  return {
    passes: [
      pass(gather, { 5: walls, 6: outflow, 7: pressure, 12: error, 13: coarse[0], 14: coarseWalls }, size),
      ...relaxCoarse.map((pipeline, i) => (
        pass(pipeline, { 5: coarseWalls, 6: error, 7: coarse[i], 13: coarse[1 - i] }, blocks(size, (i * BLOCK) / 2))
      )),
      pass(correct, { ...fine[0], 9: coarse[0] }, blocks(cells, 0)),
      second,
    ],
    destroy,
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

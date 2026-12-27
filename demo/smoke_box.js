// Set up the smoke simulation and lighting shared by the demo and benchmark.

import { bindGroup, computeMaker } from './sea.js';

// Uniform buffer sizes in bytes, including the padding in `SmokeStep` and `SmokeView`
// in `smoke_scene.wesl`.
const STEP_BYTES = 128;
export const VIEW_BYTES = 96;

// Advance in fixed steps of `STEP` seconds, up to `MOST_STEPS` per frame.
export const STEP = 1 / 60;
export const MOST_STEPS = 2;

// Number of samples along each edge of the repeating 3D curl pattern.
const DETAIL_SIDE = 64;

// Each workgroup covers a 4 × 4 × 4 block in the texture it writes.
const GROUP = 4;

// Create a smoke grid with `cells` counts along x, y and z and a positive cell width
// `spacing` in metres. Use multiples of 8 so the half-size lighting grid also fits
// whole workgroups. Each `sweeps` iteration updates even cells and then odd cells.
// Start with 8 sweeps per step and use at least 4.
//
// Pass `smoke_step` and `smoke_light` in that order and a `SmokeView` uniform buffer
// for lighting. Call `destroy` when finished with the box.
export async function createSmokeBox(device, [stepShader, lightShader], viewBuffer, { cells, spacing, sweeps = 8 }) {
  const compute = computeMaker(device);
  const [move, spin, push, measure, relaxEven, relaxOdd, release, light, bake] = await Promise.all([
    compute(stepShader, 'move_gas'),
    compute(stepShader, 'measure_spin'),
    compute(stepShader, 'push_gas'),
    compute(stepShader, 'measure_outflow'),
    compute(stepShader, 'relax', 'auto', { parity: 0 }),
    compute(stepShader, 'relax', 'auto', { parity: 1 }),
    compute(stepShader, 'release'),
    compute(lightShader, 'light_smoke'),
    compute(lightShader, 'bake_detail'),
  ]);

  const usage = GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING;
  const textures = [];
  const volume = (label, format, size = cells, extra = 0) => {
    const texture = device.createTexture({ label, size, dimension: '3d', format, usage: usage | extra });
    textures.push(texture);
    return texture;
  };
  const velocityTextures = [0, 1].map((i) => volume(`velocity ${i}`, 'rgba16float'));
  const gasTextures = [0, 1].map((i) => volume(`gas ${i}`, 'rgba16float'));
  const spinTexture = volume('spin', 'rgba16float');
  const wallsTexture = volume('walls', 'rgba16float');
  const pressureTexture = volume('pressure', 'r32float');

  // Keep both measurements so the demo can show how much the pressure correction helped.
  const outflowTexture = volume('outflow', 'r32float', cells, GPUTextureUsage.COPY_SRC);
  const leftTexture = volume('outflow left', 'r32float', cells, GPUTextureUsage.COPY_SRC);
  const lightTexture = volume('light', 'rgba16float', cells.map((n) => n / 2));
  const detailTexture = volume('detail', 'rgba16float', [DETAIL_SIDE, DETAIL_SIDE, DETAIL_SIDE]);

  const linear = { magFilter: 'linear', minFilter: 'linear' };
  const smooth = device.createSampler(linear);
  const repeating = device.createSampler({ ...linear, addressModeU: 'repeat', addressModeV: 'repeat', addressModeW: 'repeat' });

  // Store each step's settings separately so a frame can use two different ball positions.
  const stepBuffers = Array.from({ length: MOST_STEPS }, (_, i) => device.createBuffer({
    label: `smoke step ${i}`, size: STEP_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  }));

  // The keys passed to `pass` are binding numbers in the corresponding shader.
  const [velocity, gas] = [velocityTextures, gasTextures].map((pair) => pair.map((texture) => texture.createView()));
  const view = (texture) => texture.createView();
  const [spins, walls, pressure, outflow, left] = [spinTexture, wallsTexture, pressureTexture, outflowTexture, leftTexture].map(view);
  const groupCounts = cells.map((n) => n / GROUP);
  const pass = (pipeline, uses) => ({
    pipeline,
    group: bindGroup(device, pipeline.getBindGroupLayout(0), Object.entries(uses).map(([at, use]) => ({ at: Number(at), use }))),
  });

  // Choose the bindings for the current velocity texture. A full step leaves velocity
  // in the other texture and smoke and heat in `gas[0]` for drawing.
  const passes = stepBuffers.map((settings) => [0, 1].map((now) => {
    const [old, next] = [velocity[now], velocity[1 - now]];
    const relax = [relaxEven, relaxOdd].map((pipeline) => pass(pipeline, { 0: settings, 5: walls, 6: outflow, 13: pressure }));
    return {
      move: [pass(move, { 0: settings, 1: smooth, 2: old, 3: gas[0], 8: next, 9: gas[1] })],
      spin: [pass(spin, { 0: settings, 1: smooth, 2: next, 11: spins })],
      push: [pass(push, { 0: settings, 2: next, 3: gas[1], 4: spins, 8: old, 9: gas[0], 10: walls })],
      measure: [pass(measure, { 0: settings, 2: old, 12: outflow })],
      relax: Array.from({ length: sweeps }, () => relax).flat(),
      release: [pass(release, { 0: settings, 2: old, 5: walls, 7: pressure, 8: next })],
    };
  }));
  const check = [0, 1].map((now) => pass(measure, { 0: stepBuffers[0], 2: velocity[now], 12: left }));
  const lighting = pass(light, { 0: viewBuffer, 1: smooth, 2: gas[0], 3: view(lightTexture) });
  let now = 0;

  const run = (encoder, { pipeline, group }, counts = groupCounts) => {
    encoder.setPipeline(pipeline);
    encoder.setBindGroup(0, group);
    encoder.dispatchWorkgroups(...counts);
  };
  const lightCounts = groupCounts.map((n) => n / 2);

  // Reuse the same curl pattern for every frame.
  const encoder = device.createCommandEncoder();
  const baking = encoder.beginComputePass();
  run(baking, pass(bake, { 4: view(detailTexture) }), [1, 1, 1].map(() => DETAIL_SIDE / GROUP));
  baking.end();
  device.queue.submit([encoder.finish()]);

  const floats = new Float32Array(STEP_BYTES / 4);
  const size = cells.map((n) => n * spacing);
  return {
    spacing,
    size,
    // Centre the grid horizontally and place its bottom layer of outside air below ground.
    // The first inner cell above that layer has its centre at ground level.
    origin: [-size[0] / 2, -1.5 * spacing, -size[2] / 2],
    gas: gas[0],
    light: view(lightTexture),
    detail: view(detailTexture),
    smooth,
    repeating,

    // Write settings for step `index`, starting at zero within each frame. Leave floats
    // 22 and 23 unused so `material` begins at byte 96 as required by `SmokeStep`.
    writeStep(index, { ball, ballRadius, ballVelocity, wind, time, source, sourceRadius, smoke, heating, material }) {
      floats.set([...ball, ballRadius, ...ballVelocity, STEP, ...this.origin, spacing, ...wind, time], 0);
      floats.set([...source, sourceRadius, smoke, heating], 16);
      const { ambient, gravity, weight, swirl, fade, cooling } = material;
      floats.set([ambient, gravity, weight, swirl, fade, cooling], 24);
      device.queue.writeBuffer(stepBuffers[index], 0, floats);
    },

    // Record one simulation step using the settings written for `index`.
    step(encoder, index = 0) {
      for (const list of Object.values(passes[index][now])) list.forEach((one) => run(encoder, one));
      now = 1 - now;
    },

    // Update the light and shadows once after the frame's last step.
    shade(encoder) {
      run(encoder, lighting, lightCounts);
    },

    // Record one benchmark stage using step slot 0. This writes the stage's outputs
    // without switching velocity textures. `relax` includes all pressure sweeps.
    repeat(encoder, name) {
      if (name === 'light') this.shade(encoder);
      else passes[0][now][name].forEach((one) => run(encoder, one));
    },

    // Measure the remaining flow imbalance using the latest corrected velocities.
    measureLeft(encoder) {
      run(encoder, check[now]);
    },
    outflowTexture,
    leftTexture,

    destroy() {
      [...textures, ...stepBuffers].forEach((resource) => resource.destroy());
    },
  };
}

// Compare the air entering and leaving each cell before and after the pressure
// correction. A balanced flow gives zero even when the air moves quickly.
export class OutflowReader {
  constructor(device, cells) {
    const [width, height, depth] = cells;
    this.size = cells;

    // Pad each row of 4-byte values to WebGPU's 256-byte copy alignment.
    this.rowBytes = Math.ceil((4 * width) / 256) * 256;
    this.bytes = this.rowBytes * height * depth;
    this.buffer = device.createBuffer({ size: 2 * this.bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    this.idle = true;
  }

  copy(encoder, box) {
    [box.outflowTexture, box.leftTexture].forEach((texture, i) => {
      encoder.copyTextureToBuffer(
        { texture },
        { buffer: this.buffer, offset: i * this.bytes, bytesPerRow: this.rowBytes, rowsPerImage: this.size[1] },
        this.size,
      );
    });
  }

  // Return the largest absolute imbalance and the root mean square (`average`) across
  // the grid, both in cell volumes per second, before and after correction.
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

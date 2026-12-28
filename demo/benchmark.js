// Measure GPU time in microseconds per simulation update. Click Run or add `?run` to the URL
// to start automatically. Use `?run=shapes` to time only the shared shape list tests,
// `?run=settings` to compare the cost and error of different settings, or `?run=<word>` to
// time only the effects with that word in their name, such as `?run=grass`.
// The console prints `BENCHMARK` followed by the results as one line of JSON.
//
// Browsers may round GPU timestamps. Timing several updates together and dividing by the
// batch size reduces the effect. A `~` marks a median batch time below `TARGET_MS` even at
// the limit of `MOST_REPEATS` updates.
//
// The capsule, wind pattern and balls stay in place between updates. A moving scene may take
// longer if it causes more collisions.

import { VIEW_BYTES as MIST_VIEW_BYTES, WINDOW_SHADERS, createMistWindow, layerFloats } from './mist_window.js';
import { FIRE_SHADERS, createFireBox } from './fire_box.js';
import { packSolids } from './scene_solids.mjs';
import { BOX_SHADERS, VIEW_BYTES, createSmokeBox } from './smoke_box.js';
import {
  BLADE_BYTES, LEAF_BYTES, STEP_BYTES, canPassBuffers, createShapeLookup, createTumbleSmoke, reactiveShader, smokeSettings, stepSettings,
} from './tumble_effects.js';
import { bakeWind } from './wind.js';

const SAMPLES = 25;
const TARGET_MS = 8;
const MOST_REPEATS = 8192;
const WARM_UP_UPDATES = 60;
const SCENE_BYTES = 240;
const ROCK_COUNT = 33 ** 3;

const status = document.querySelector('#status');
const button = document.querySelector('button');
const rows = document.querySelector('tbody');

// `count` is the number of elements, `stride` is the size of one element in bytes and
// `perGroup` is the number of elements one workgroup updates.
//
// With `meadow` enabled, grass skips individual updates for distant blades. Add the shared
// grass grid time to the near-blades time before comparing with the cost of all blades.
//
// To time trees and ropes separately, `reads` supplies fixed inputs at binding 2. Ropes hang
// from tree point 8. Trees use the first two rope points to find the direction of the pull.
// `floats` and `at` give the buffer length and starting offset in 32-bit floats.
//
// `prepare` names an entry point that fills an extra buffer once, before the timing starts.
const EFFECTS = [
  { name: 'Ropes of 32 points', shader: 'swing', entry: 'step_swing', count: 256 * 32, stride: 32, perGroup: 32, reads: { floats: 64 * 16, at: 8 * 16 + 12, values: [3.95, 2.49, -2.45] } },
  { name: 'Flags of 512 points', shader: 'flag', entry: 'step_flag', count: 64 * 512, stride: 32, perGroup: 512 },
  { name: 'Trees of 64 points', shader: 'tree', entry: 'step_tree', count: 256 * 64, stride: 64, perGroup: 64, reads: { floats: 32 * 8, at: 8, values: [0, -0.07, 0] }, prepare: { entry: 'prepare_tree', binding: 3, bytes: 64 * 64 } },
  { name: 'Hair of 12 points', shader: 'hair', entry: 'step_hair', count: 16384 * 12, stride: 32, perGroup: 64 * 12 },
  { name: 'Grass, every blade', shader: 'grass', entry: 'step_grass', count: 100000, stride: 16, perGroup: 64, rock: true },
  { name: 'Grass, near blades only', shader: 'grass', entry: 'step_grass', count: 100000, stride: 16, perGroup: 64, rock: true, meadow: true },
  { name: 'Grass, every blade', shader: 'grass', entry: 'step_grass', count: 1000000, stride: 16, perGroup: 64, rock: true },
  { name: 'Grass, near blades only', shader: 'grass', entry: 'step_grass', count: 1000000, stride: 16, perGroup: 64, rock: true, meadow: true },
  { name: 'Shared grass grid, 96 × 96', shader: 'meadow', entry: 'step_meadow', count: 96 * 96, stride: 24, perGroup: 64 },
];

// Time ropes and sheets that hang still. Each workgroup updates one object of `size` points. Give
// `ballSpeed` in metres per second for a ball that touches the ropes. While it moves, it keeps
// them awake.
const HANGING = [
  { name: 'Ropes of 32 points at rest', shader: 'benchmark_ropes', entry: 'step_ropes', objects: 256, size: 32, ballSpeed: 0 },
  { name: 'Ropes of 32 points beside a moving ball', shader: 'benchmark_ropes', entry: 'step_ropes', objects: 256, size: 32, ballSpeed: 1 },
  { name: 'Flags of 512 points at rest', shader: 'benchmark_sheets', entry: 'step_sheets', objects: 64, size: 512 },
];

// Compare the cost and the error of ropes and sheets as they swing for `SWING_FRAMES` frames.
// `spacing` is the length in metres of a link along a row of `width` points. The first entry in
// `settings` is the reference that the others are compared with. A negative `least_speed` keeps
// everything awake. These run only with `?run=settings`.
const SWING_FRAMES = 180;
const SETTINGS = [
  {
    name: 'Rope', shader: 'benchmark_ropes', entry: 'step_ropes', objects: 256, size: 32, width: 32, spacing: 0.07,
    settings: [128, 32, 16, 8, 6, 4, 2, 1].map((steps_per_frame) => ({ steps_per_frame })),
  },
  {
    name: 'Sheet', shader: 'benchmark_sheets', entry: 'step_sheets', objects: 64, size: 512, width: 32, spacing: 0.05,
    settings: [80, 20, 10, 6, 4, 2, 1].map((steps_per_frame) => ({ steps_per_frame })),
  },
];

// One grid update runs all listed passes in order, swapping the two buffers after each pass.
// With `rests`, tiles where nothing moves are skipped. Time those after `REST_STEPS` updates,
// when the ball has stopped making waves. The time includes a small pass that counts the steps.
const REST_STEPS = 3000;
// Match `rest_steps_before_start` in `gale_gpu::dynamics::rest`.
const FIRST_STEP = 0x10000;
const GRIDS = [128, 256, 1024].flatMap((size) => [
  { name: `Water, ${size} × ${size}`, shader: 'benchmark_water', passes: ['step_water'], stride: 8, size },
  { name: `Water at rest, ${size} × ${size}`, shader: 'benchmark_water', passes: ['step_water'], stride: 8, size, rests: true },
  { name: `Soft ground, ${size} × ${size}`, shader: 'benchmark_ground', passes: ['press_ground', 'spread_ground', 'spread_ground'], stride: 12, size },
  { name: `Soft ground at rest, ${size} × ${size}`, shader: 'benchmark_ground', passes: ['press_ground', 'spread_ground', 'spread_ground'], stride: 12, size, rests: true },
]);

// Compare full smoke steps at three resolutions of the same 4 m × 6 m × 4 m box. At demo
// resolution, also measure each stage separately. Lighting runs once per frame and is
// timed separately from a simulation step.
const GAS_STAGES = ['step', 'move', 'spin', 'push', 'measure', 'relax', 'release', 'light'];
const SMOKE = [
  { cells: [64, 96, 64], passes: GAS_STAGES },
  { cells: [48, 72, 48], passes: ['step'] },
  { cells: [96, 144, 96], passes: ['step'] },
];

// Use the fire demo's grid. Each step runs twice as many pressure passes as a smoke step and
// also solves a coarse grid.
const FIRE = [{ cells: [64, 96, 64], passes: GAS_STAGES }];

// Compare full steps on the demo's 16 m × 2 m × 16 m grid with sharpening off,
// with only air sharpened and with both air and mist sharpened. For the last
// case, also time each stage and lighting separately.
const MIST = [
  { cells: [128, 16, 128], sharpen: 'air and mist', passes: ['step', 'move', 'sharpen', 'spin', 'push', 'measure', 'relax', 'release', 'light'] },
  { cells: [128, 16, 128], sharpen: 'air', passes: ['step'] },
  { cells: [128, 16, 128], sharpen: 'nothing', passes: ['step'] },
];

// Compare grass, leaf and smoke update times as the number of shapes increases.
const SHAPE_COUNTS = [0, 1, 4, 16, 64];
const SHAPE_BLADES = 100_000;
const SHAPE_LEAVES = 100_000;

// Warm up each simulation in batches of four steps. Use a multiple of 4.
const GAS_STEPS = 240;

async function loadText(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path} is missing. Run: cargo run --example link_demo`);
  return response.text();
}

// Keep the wind pattern fixed with a mean speed of 5 m/s. Reuse the same capsule each update.
function sceneData(hasMeadow) {
  const scene = new ArrayBuffer(SCENE_BYTES);
  const floats = new Float32Array(scene);
  const integers = new Uint32Array(scene);
  floats.set([0, 3.4, 9.5, 1 / 60], 16);
  floats.set([1, 0.3, 0, 0.3], 20);
  floats.set([1, 1.1, 0], 24);
  floats.set([1, 0, 0.5], 28);
  floats.set([4.8, 0, 1.4, 3], 32);
  floats.set([0, 0, 0, 1.25], 36);
  floats.set([64, 64, 64], 40);

  // Match the gust and eddy counts in `main.js`. On each axis, both counts
  // must be multiples of `wind_cells` in `breeze.wesl` so whole tiles fit.
  integers.set([8, 8, 8], 44);
  integers.set([40, 40, 40], 48);

  integers[55] = Number(hasMeadow);
  integers[56] = 1;
  return scene;
}

// Return the x and z coordinates of item `i`. Spread `count` items evenly across a disc
// whose radius is `radius` metres.
function spread(i, count, radius) {
  const away = radius * Math.sqrt((i + 0.5) / count);
  return [away * Math.cos(2.399963 * i), away * Math.sin(2.399963 * i)];
}

// Alternate balls, capsules and boxes across the field. Vary their orientations but give all
// shapes the same velocity and spin.
function scatteredSolids(count) {
  return Array.from({ length: count }, (_, i) => {
    const [x, z] = spread(i, count, 4);
    const angle = 0.5 * i;
    return {
      position: [x, 0.25, z],
      orientation: [0.6 * Math.sin(angle), 0, 0.8 * Math.sin(angle), Math.cos(angle)],
      halfSize: [[0, 0, 0], [0, 0.2, 0], [0.2, 0.15, 0.25]][i % 3],
      radius: [0.25, 0.15, 0.02][i % 3],
      velocity: [0.5, 0, 0.3],
      spin: [0, 1, 0.5],
    };
  });
}

class Benchmark {
  constructor(device, constants) {
    this.device = device;
    this.constants = constants;
    this.queries = device.createQuerySet({ type: 'timestamp', count: 2 * SAMPLES });
    this.resolved = device.createBuffer({ size: 16 * SAMPLES, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    this.readback = device.createBuffer({ size: 16 * SAMPLES, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  }

  async module(shader) {
    return this.device.createShaderModule({ label: shader, code: await loadText(`generated/${shader}.wgsl`) });
  }

  async pipeline(shader, entryPoint, settings = {}) {
    const module = await this.module(shader);
    return this.device.createComputePipelineAsync({
      label: entryPoint,
      layout: 'auto',
      compute: { module, entryPoint, constants: { ...this.constants[shader], ...settings } },
    });
  }

  buffer(size, usage, data) {
    const buffer = this.device.createBuffer({ size, usage: usage | GPUBufferUsage.COPY_DST });
    if (data) this.device.queue.writeBuffer(buffer, 0, data);
    return buffer;
  }

  group(pipeline, buffers, others = []) {
    const entries = Object.entries(buffers).map(([binding, buffer]) => ({ binding: Number(binding), resource: { buffer } }));
    return this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [...entries, ...others] });
  }

  // Time `count` batches of `repeats` updates, up to `SAMPLES` batches. Return the batch
  // times in milliseconds, shortest first.
  async time(update, repeats, count = 1) {
    const encoder = this.device.createCommandEncoder();
    for (let i = 0; i < count; i++) {
      const pass = encoder.beginComputePass({
        timestampWrites: { querySet: this.queries, beginningOfPassWriteIndex: 2 * i, endOfPassWriteIndex: 2 * i + 1 },
      });
      for (let j = 0; j < repeats; j++) update(pass);
      pass.end();
    }
    encoder.resolveQuerySet(this.queries, 0, 2 * count, this.resolved, 0);
    encoder.copyBufferToBuffer(this.resolved, 0, this.readback, 0, 16 * count);
    this.device.queue.submit([encoder.finish()]);

    await this.readback.mapAsync(GPUMapMode.READ);
    const stamps = new BigInt64Array(this.readback.getMappedRange().slice(0, 16 * count));
    this.readback.unmap();
    const passes = Array.from({ length: count }, (_, i) => Number(stamps[2 * i + 1] - stamps[2 * i]) / 1e6);
    return passes.sort((a, b) => a - b);
  }

  // After warm-up, double the batch size until the median reaches `TARGET_MS` or the batch
  // contains `MOST_REPEATS` updates.
  async measure(update) {
    for (let i = 0; i < WARM_UP_UPDATES; i += 4) await this.time(update, 4);
    for (let repeats = 1; ; repeats *= 2) {
      // Try one batch before spending time on a full set of samples.
      const isLast = repeats >= MOST_REPEATS;
      const [first] = await this.time(update, repeats);
      if (repeats >= 1024 &&!(first > 0)) throw new Error('The GPU timer does not advance.');
      if (!isLast && first < TARGET_MS) continue;

      const passes = await this.time(update, repeats, SAMPLES);
      const isRough = passes[SAMPLES >> 1] < TARGET_MS;
      if (isRough && !isLast) continue;

      const [median, fastest, slowest] = [SAMPLES >> 1, 0, SAMPLES - 1].map((i) => (1000 * passes[i]) / repeats);
      return { median, fastest, slowest, repeats, isRough };
    }
  }

  async effect({ shader, entry, count, stride, perGroup, reads, prepare, rock, meadow }, rockBuffer, windEntries) {
    const pipeline = await this.pipeline(shader, entry);
    const buffers = {
      0: this.buffer(SCENE_BYTES, GPUBufferUsage.UNIFORM, sceneData(meadow)),
      1: this.buffer(count * stride, GPUBufferUsage.STORAGE),
    };
    if (reads) {
      const data = new Float32Array(reads.floats);
      data.set(reads.values, reads.at);
      buffers[2] = this.buffer(data.byteLength, GPUBufferUsage.STORAGE, data);
    }
    if (prepare) {
      const once = await this.pipeline(shader, prepare.entry);
      const prepared = this.buffer(prepare.bytes, GPUBufferUsage.STORAGE);
      buffers[prepare.binding] = prepared;
      await this.time((pass) => {
        pass.setPipeline(once);
        pass.setBindGroup(0, this.group(once, { [prepare.binding]: prepared }));
        pass.dispatchWorkgroups(1);
      }, 1);
    }
    const group = this.group(pipeline, { ...buffers, ...(rock ? { 13: rockBuffer } : {}) }, windEntries);
    const result = await this.measure((pass) => {
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(Math.ceil(count / perGroup));
    });
    Object.values(buffers).forEach((buffer) => buffer.destroy());
    return result;
  }

  // Prepare ropes or sheets that hang and swing. `update` steps them all by one frame.
  async hanging({ shader, entry, objects, size, ballSpeed }, settings) {
    const [count, step] = await Promise.all([this.pipeline('benchmark_tiles', 'count_step'), this.pipeline(shader, entry, settings)]);
    const moved = this.buffer(4 + 4 * objects, GPUBufferUsage.STORAGE);
    const points = this.buffer(objects * size * 32, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);

    // Put a ball with a radius of 0.2 m beside the ropes. Its layout is that of `Solid_3d`.
    const ball = this.buffer(80, GPUBufferUsage.UNIFORM, new Float32Array([
      0.3, -1, 0, 0.2, 0, 0, 0, 1, 0, 0, 0, 0, ballSpeed ?? 0, 0, 0, 0, 0, 0, 0, 0,
    ]));
    const counter = this.group(count, { 3: moved });
    const group = this.group(step, { ...(shader === 'benchmark_ropes' ? { 0: ball } : {}), 1: points, 3: moved });
    const update = (pass) => {
      pass.setPipeline(count);
      pass.setBindGroup(0, counter);
      pass.dispatchWorkgroups(1);
      pass.setPipeline(step);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(objects);
    };

    // Start awake.
    this.device.queue.writeBuffer(moved, 0, new Uint32Array(1 + objects).fill(FIRST_STEP));
    return { update, points, destroy: () => [moved, points, ball].forEach((buffer) => buffer.destroy()) };
  }

  // Time ropes or sheets once everything hangs still.
  async resting(entry) {
    const { update, destroy } = await this.hanging(entry);
    for (let i = 0; i < REST_STEPS; i += 20) await this.time(update, 20);
    const result = await this.measure(update);
    destroy();
    return result;
  }

  async read(buffer, size) {
    const copy = this.device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const encoder = this.device.createCommandEncoder();
    encoder.copyBufferToBuffer(buffer, 0, copy, 0, size);
    this.device.queue.submit([encoder.finish()]);
    await copy.mapAsync(GPUMapMode.READ);
    const floats = new Float32Array(copy.getMappedRange().slice(0));
    copy.destroy();
    return floats;
  }

  // Let the first rope or sheet swing under each group of settings, then time it. Report the
  // greatest stretch of any link along the rows in percent, looking at every sixth frame, and the
  // mean distance from the reference in centimetres.
  async compareSettings({ name, settings, width, spacing, ...entry }, report) {
    let reference;
    for (const setting of settings) {
      const { update, points, destroy } = await this.hanging(entry, { ...setting, least_speed: -1 });
      const path = [];
      let stretch = 0;
      for (let frame = 6; frame <= SWING_FRAMES; frame += 6) {
        await this.time(update, 6);
        const states = await this.read(points, 32 * entry.size);
        const at = Array.from({ length: entry.size }, (_, i) => states.subarray(8 * i, 8 * i + 3));
        path.push(at);
        const links = at.flatMap((point, i) => (i % width === 0 ? [] : Math.hypot(...point.map((v, axis) => v - at[i - 1][axis]))));
        stretch = Math.max(stretch, 100 * (Math.max(...links) / spacing - 1));
      }
      reference ??= path;
      const travelled = Math.max(...path[0].map((point, i) => Math.hypot(...point.map((v, axis) => v - path[4][i][axis]))));
      if (!(travelled > 0.1)) throw new Error(`${name} did not swing.`);
      const gaps = path.flatMap((at, i) => at.map((point, j) => Math.hypot(...point.map((v, axis) => v - reference[i][j][axis]))));
      const apart = (100 * gaps.reduce((sum, gap) => sum + gap, 0)) / gaps.length;
      const words = Object.entries(setting).map(([key, value]) => `${key.replaceAll('_', ' ')} ${value}`).join(', ');
      const shown = `${stretch.toFixed(2)}% stretch, ${apart.toFixed(1)} cm off`;
      report({ name: `${name}, ${words}: ${shown}`, count: entry.objects * entry.size, ...await this.measure(update) });
      destroy();
    }
  }

  async grid({ shader, passes, stride, size, rests }) {
    // Centre the ball with its bottom 10 cm below the surface. Cells are 2.5 cm wide.
    const data = new ArrayBuffer(32);
    new Float32Array(data).set([0.0125 * size, 0.2, 0.0125 * size, 0, 1 / 120]);
    new Uint32Array(data)[3] = size;
    const settings = this.buffer(32, GPUBufferUsage.UNIFORM, data);
    const copies = [0, 1].map(() => this.buffer(size * size * stride, GPUBufferUsage.STORAGE));
    const tiles = Math.ceil(size / 8);
    const [moved, phases] = [4 + 4 * tiles * tiles, 4 * tiles * tiles].map((size) => this.buffer(size, GPUBufferUsage.STORAGE));
    const steps = [];
    for (const [i, entry] of passes.entries()) {
      // Only the first pass of an update notes which tiles move.
      const pipeline = await this.pipeline(shader, rests ? `${entry}_tiles` : entry);
      const resting = { ...(i === 0 ? { 3: moved } : {}), 4: phases };
      const groups = [0, 1].map((from) => this.group(pipeline, {
        0: settings, 1: copies[from], 2: copies[1 - from], ...(rests ? resting : {}),
      }));
      steps.push({ pipeline, groups });
    }

    // For a grid that can rest, find the tiles that still move before each update.
    const checks = [];
    if (rests) {
      const [count, check] = await Promise.all(['count_step', 'check_tiles'].map((entry) => this.pipeline('benchmark_tiles', entry)));
      checks.push([count, this.group(count, { 3: moved }), 1]);
      checks.push([check, this.group(check, { 0: settings, 3: moved, 4: phases }), Math.ceil((tiles * tiles) / 64)]);
    }
    let newest = 0;
    const update = (pass) => {
      for (const [pipeline, group, groups] of checks) {
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, group);
        pass.dispatchWorkgroups(groups);
      }
      for (const { pipeline, groups } of steps) {
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, groups[newest]);
        pass.dispatchWorkgroups(tiles, tiles);
        newest = 1 - newest;
      }
    };

    // Start awake and give the waves and slopes time to settle before timing a grid at rest.
    this.device.queue.writeBuffer(moved, 0, new Uint32Array(1 + tiles * tiles).fill(FIRST_STEP));
    if (rests) for (let i = 0; i < REST_STEPS; i += 100) await this.time(update, 100);
    const result = await this.measure(update);
    [settings, moved, phases, ...copies].forEach((buffer) => buffer.destroy());
    return result;
  }

  // Give the plume 240 steps to rise around a stationary ball before timing the requested stages.
  async smoke({ cells, passes }, report) {
    const viewBuffer = this.buffer(VIEW_BYTES, GPUBufferUsage.UNIFORM);
    const shaders = await Promise.all(BOX_SHADERS.map((name) => this.module(name)));
    const box = await createSmokeBox(this.device, shaders, viewBuffer, { cells, spacing: 4 / cells[0] });
    const ball = [0.3, 1.8, 0];
    this.device.queue.writeBuffer(viewBuffer, 0, new Float32Array([
      0, 2.5, 8, 0.001, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, -1, box.spacing, ...box.origin, 0.35, ...ball, 10,
    ]));
    box.writeStep(0, {
      ball,
      ballRadius: 0.35,
      ballVelocity: [0, 0, 0],
      wind: [0.3, 0, 0.1],
      time: 0,
      source: [0, 0.25, 0],
      sourceRadius: 0.32,
      smoke: 1,
      heating: 200,
      material: { ambient: 290, gravity: 9.8, weight: 0.2, swirl: 4, fade: 0.12, cooling: 0.35 },
    });
    await this.stages('Smoke', box, passes, report);
    [box, viewBuffer].forEach((resource) => resource.destroy());
  }

  // Allow 240 steps for the fire to develop beside a stationary ball. Then time the
  // selected stages.
  async fire({ cells, passes }, report) {
    const viewBuffer = this.buffer(VIEW_BYTES, GPUBufferUsage.UNIFORM);
    const shaders = await Promise.all(FIRE_SHADERS.map((name) => this.module(name)));
    const box = await createFireBox(this.device, shaders, viewBuffer, { cells, spacing: 0.18 });
    const ball = [0.6, 3, 0];
    this.device.queue.writeBuffer(viewBuffer, 0, new Float32Array([
      0, 6, 20, 0.001, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, -1, box.spacing, ...box.origin, 0.7, ...ball, 5,
    ]));
    box.writeStep(0, {
      ball,
      ballRadius: 0.7,
      ballVelocity: [0, 0, 0],
      wind: [0.5, 0, 0.1],
      time: 0,
      source: [0, 0.1, 0],
      sourceRadius: 1,
      heating: 450,
      material: { ambient: 285, gravity: 16, weight: 0, swirl: 4, fade: 0.15, cooling: 0 },
      puff: [0, 0, 0],
      puffRadius: 0,
      fuel: 7,
      usedAir: 0.2,
      fire: { ignition: 700, burnRate: 8, heat: 1900, soot: 2.5, cooling: 0.08 },
    });
    await this.stages('Fire', box, passes, report);
    [box, viewBuffer].forEach((resource) => resource.destroy());
  }

  // Keep the grid and walker positions fixed while assigning the walker a velocity of 2
  // m/s along x. This pushes the mist without shifting the grid during timing.
  async mist({ cells, sharpen, passes }, report) {
    const viewBuffer = this.buffer(MIST_VIEW_BYTES, GPUBufferUsage.UNIFORM);
    const shaders = await Promise.all(WINDOW_SHADERS.map((name) => this.module(name)));
    const grid = await createMistWindow(this.device, shaders, viewBuffer, { cells, spacing: 1 / 8 });
    const [air, gas] = ['air', 'mist'].map((name) => sharpen.includes(name));
    grid.setSharpness({ air, gas });
    const layer = { density: 1, depth: 0.4, patchiness: 0.3, patchSize: 3, refill: 0.1 };
    const settings = {
      feet: [0, 0.1, 0],
      ground: 0.1,
      walkerRadius: 0.35,
      walkerHeight: 1.75,
      walkerVelocity: [2, 0, 0],
      wind: [0.3, 0, 0.1],
      drift: [0, 0],
      material: { ambient: 290, gravity: 9.8, weight: 0.3, swirl: air ? 0.5 : 2, fade: 0, cooling: 0 },
      layer,
    };

    // Fill the grid once, then write the same position again to set the shift to zero.
    grid.writeStep(0, settings);
    await this.time((pass) => grid.step(pass), 1);
    grid.writeStep(0, settings);
    const view = new ArrayBuffer(MIST_VIEW_BYTES);
    new Float32Array(view).set([0, 3, 9, 0.001, 1, 0, 0, 0, 0, 1, 0, 1.2, 0, 0, -1, 1 / 8], 0);
    new Int32Array(view).set(grid.corner, 16);
    new Float32Array(view).set([0, 0, 0.1, 0, 0.35, 0, 0, 1.75], 19);
    new Float32Array(view).set(layerFloats(layer), 28);
    this.device.queue.writeBuffer(viewBuffer, 0, view);
    await this.stages(`Mist sharpening ${sharpen}`, grid, passes, report);
    [grid, viewBuffer].forEach((resource) => resource.destroy());
  }

  // Time grass, leaves and smoke with `count` shapes. Reuse the same positions and
  // orientations each update while supplying nonzero velocities and spins.
  async shapes(count, windEntries, report) {
    const list = packSolids(scatteredSolids(count));
    const solids = this.buffer(list.byteLength, GPUBufferUsage.STORAGE, list);
    const lookup = await createShapeLookup(this.device, canPassBuffers() ? await this.module('tumble_near') : null, solids);
    const velocity = [0.6, 0, 0.17];
    const settings = this.buffer(STEP_BYTES, GPUBufferUsage.UNIFORM, stepSettings({ dt: 1 / 60, frame: 1, velocity, drift: [0, 0, 0] }));
    const title = `${count} shape${count === 1 ? '' : 's'}`;

    // Without the grid of nearby shapes, the effects below check the whole list.
    if (canPassBuffers()) {
      report({ name: `Noting nearby shapes, ${title}`, count, ...await this.measure((pass) => lookup.record(pass)) });
    }

    // Start the leaves flat and at rest at heights from 0.02 m to just under 1.02 m.
    const leafData = new Float32Array((SHAPE_LEAVES * LEAF_BYTES) / 4);
    for (let i = 0; i < SHAPE_LEAVES; i++) {
      const [x, z] = spread(i, SHAPE_LEAVES, 5);
      leafData.set([x, 0.02 + ((0.618034 * i) % 1), z], (i * LEAF_BYTES) / 4);
      leafData[(i * LEAF_BYTES) / 4 + 11] = 1;
    }
    const particles = [
      { name: 'Grass', shader: 'tumble_grass', entry: 'step_grass', count: SHAPE_BLADES, data: new Float32Array((SHAPE_BLADES * BLADE_BYTES) / 4) },
      { name: 'Leaves', shader: 'tumble_leaves', entry: 'step_leaves', count: SHAPE_LEAVES, data: leafData },
    ];
    for (const { name, shader, entry, count: elements, data } of particles) {
      const pipeline = await this.pipeline(reactiveShader(shader), entry);
      const states = this.buffer(data.byteLength, GPUBufferUsage.STORAGE, data);
      const group = this.group(pipeline, { 0: settings, 1: states, ...lookup.uses }, windEntries);
      const result = await this.measure((pass) => {
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, group);
        pass.dispatchWorkgroups(Math.ceil(elements / 64));
      });
      report({ name: `${name}, ${title}`, count: elements, ...result });
      states.destroy();
    }

    // Time both the full smoke step and `push`, the only stage that reads the shape list.
    const shaders = await Promise.all(['gas_passes', reactiveShader('tumble_smoke_step')].map((name) => this.module(name)));
    const smoke = await createTumbleSmoke(this.device, shaders, lookup.uses);
    smoke.writeStep(0, smokeSettings({ velocity: [0.3, 0, 0.1], time: 0, secondsAgo: 0 }));
    await this.stages(`Smoke, ${title}`, smoke, ['step', 'push'], report);
    [smoke, solids, settings].forEach((resource) => resource.destroy());
  }

  // Run the warm-up steps, then report timings for each requested stage or full step.
  async stages(title, grid, passes, report) {
    const { cells } = grid;
    for (let i = 0; i < GAS_STEPS; i += 4) await this.time((pass) => grid.step(pass), 4);
    for (const name of passes) {
      const isWhole = name === 'step';
      const result = await this.measure((pass) => (isWhole ? grid.step(pass) : grid.repeat(pass, name)));
      report({
        name: `${title}, ${cells.join(' × ')}, ${isWhole ? 'whole step' : name}`,
        count: cells[0] * cells[1] * cells[2],
        ...result,
      });
    }
  }

  // Compute distances to the rock once, outside the timed grass updates.
  async bakeRock() {
    const pipeline = await this.pipeline('bake_rock', 'bake_rock');
    const rock = this.buffer(ROCK_COUNT * 4, GPUBufferUsage.STORAGE);
    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, this.group(pipeline, { 0: rock }));
    pass.dispatchWorkgroups(Math.ceil(ROCK_COUNT / 64));
    pass.end();
    this.device.queue.submit([encoder.finish()]);
    return rock;
  }
}

function addRow({ name, count, median, fastest, slowest, isRough }) {
  const row = rows.insertRow();
  const cells = [name, count.toLocaleString('en'), (isRough ? '~' : '') + median.toFixed(1), fastest.toFixed(1), slowest.toFixed(1), ((1000 * median) / count).toFixed(2)];
  cells.forEach((text) => { row.insertCell().textContent = text; });
}

async function run() {
  rows.replaceChildren();
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('This browser has no WebGPU.');
  if (!adapter.features.has('timestamp-query')) throw new Error('This browser cannot time the GPU.');
  const device = await adapter.requestDevice({ requiredFeatures: ['timestamp-query'] });
  try {
    await measureAll(adapter, device);
  } finally {
    device.destroy();
  }
}

// Ropes, cloth and trees pass pointers to memory that a workgroup shares.
function canShareMemory() {
  return navigator.gpu.wgslLanguageFeatures?.has('unrestricted_pointer_parameters') ?? false;
}

async function measureAll(adapter, device) {
  // Record the first device error and check for it before reporting each result.
  let failure = null;
  device.lost.then((info) => { failure ??= `The graphics device was lost. ${info.message}`; });
  device.addEventListener('uncapturederror', (event) => { failure ??= event.error.message; });

  const { vendor, architecture, description } = adapter.info;
  const gpu = [vendor, architecture, description].filter(Boolean).join(' ');
  const benchmark = new Benchmark(device, JSON.parse(await loadText('generated/constants.json')));
  const wind = await bakeWind(device, await benchmark.module('bake_wind'));
  const results = [];
  const report = (result) => {
    if (failure) throw new Error(`${result.name}: ${failure}`);
    results.push(result);
    addRow(result);
  };
  const only = (new URLSearchParams(location.search).get('run') ?? '').toLowerCase();
  if (only === 'settings') {
    if (!canShareMemory()) throw new Error('This browser cannot run the ropes and sheets.');
    for (const entry of SETTINGS) {
      status.textContent = `Comparing settings on ${gpu}: ${entry.name}`;
      await benchmark.compareSettings(entry, report);
    }
  } else if (only !== 'shapes') await measureEffects(benchmark, gpu, wind, only, report);
  for (const count of only && only !== 'shapes' ? [] : SHAPE_COUNTS) {
    status.textContent = `Measuring on ${gpu}: ${count} shapes`;
    await benchmark.shapes(count, wind, report);
  }
  status.textContent = `Finished on ${gpu}.`;
  console.log(`BENCHMARK ${JSON.stringify({ gpu, results })}`);
}

// Time individual effect scenes separately from the shared shape list tests. Skip those whose
// names don't contain `only`.
async function measureEffects(benchmark, gpu, wind, only, report) {
  const rock = await benchmark.bakeRock();

  // Skip ropes, flags and trees when the browser cannot pass pointers to shared workgroup
  // memory.
  const effects = EFFECTS.filter(({ shader }) => canShareMemory() || !benchmark.constants[shader]);
  const hanging = HANGING.filter(canShareMemory);
  const measures = [
    ...effects.map((entry) => [entry, entry.count, () => benchmark.effect(entry, rock, wind)]),
    ...hanging.map((entry) => [entry, entry.objects * entry.size, () => benchmark.resting(entry)]),
    ...GRIDS.map((entry) => [entry, entry.size ** 2, () => benchmark.grid(entry)]),
  ];
  for (const [{ name }, count, measure] of measures.filter(([entry]) => entry.name.toLowerCase().includes(only))) {
    status.textContent = `Measuring on ${gpu}: ${name}`;
    report({ name, count, ...await measure() });
  }
  const gases = [...SMOKE.map((entry) => ['smoke', entry]), ...FIRE.map((entry) => ['fire', entry]),...MIST.map((entry) => ['mist', entry])];
  for (const [kind, entry] of gases.filter(([name]) => name.includes(only))) {
    status.textContent = `Measuring on ${gpu}: ${kind}, ${entry.cells.join(' × ')}`;
    await benchmark[kind](entry, report);
  }
}

async function start() {
  button.disabled = true;
  try {
    await run();
  } catch (error) {
    status.textContent = error.message;
    console.error(`BENCHMARK FAILED ${error.message}`);
  } finally {
    button.disabled = false;
  }
}

button.addEventListener('click', start);
if (new URLSearchParams(location.search).has('run')) start();

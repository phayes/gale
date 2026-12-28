// Check the shape data sent to the GPU and how the tumble demo handles grabs and jumps.
// Run `node --test demo/scene_solids.test.mjs` from the repository root.

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { packSolids, solidsBufferSize, velocityAt } from './scene_solids.mjs';
import { createWorld } from './tumble_world.mjs';

// Use the same shapes as `two_solids` in `crates/gale_host/tests/scene.rs` so both tests can
// share the expected bytes.
const TWO_SOLIDS = [
  { position: [1, 2, 3], orientation: [0.5, 0.5, 0.5, 0.5], halfSize: [4, 5, 6], radius: 0.25, velocity: [7, 8, 9], spin: [0.125, 0.375, 0.625] },
  { position: [-1, -2, -3], orientation: [0, 0, 0, 1], halfSize: [0, 1.5, 0], radius: 0.75, velocity: [0, 0, 0], spin: [0, 0, 0] },
];

test('packs the same bytes as gale_host', () => {
  const expected = readFileSync(new URL('../crates/gale_host/tests/two_solids.hex', import.meta.url), 'utf8');
  assert.equal(Buffer.from(packSolids(TWO_SOLIDS)).toString('hex'), expected.replaceAll('\n', ''));
});

test('an empty list still fills the smallest buffer', () => {
  assert.equal(solidsBufferSize(0), 96);
  assert.deepEqual(new Uint8Array(packSolids([])), new Uint8Array(96));
});

test('finds the velocity away from the centre of mass', () => {
  // Spin adds (1, 2, 3) × (4, 5, 6) = (−3, 6, −3) to the centre's velocity.
  const motion = { velocity: [10, 20, 30], spin: [1, 2, 3], centreOfMass: [1, 1, 1] };
  assert.deepEqual(velocityAt([5, 6, 7], motion), [7, 26, 27]);
});

test('each shape moves at the velocity it reports', async () => {
  // Over 1 ms, a turning shape moves nearly straight. Its displacement divided by time
  // should be close to its reported velocity.
  const seconds = 1e-3;
  const world = await createWorld(seconds);
  const before = world.solids();
  world.step();
  const after = world.solids();
  assert.equal(after.length, world.count);

  after.forEach(({ position, velocity }, i) => {
    const moved = position.map((value, axis) => (value - before[i].position[axis]) / seconds);
    moved.forEach((speed, axis) => assert.ok(Math.abs(speed - velocity[axis]) < 0.02, `shape ${i}: ${moved} is not ${velocity}`));
  });

  // The hammer's head and handle turn around the same centre of mass at different distances.
  // Their velocities should differ.
  const [handle, head] = after.slice(-2);
  assert.ok(Math.hypot(...handle.velocity.map((value, axis) => value - head.velocity[axis])) > 0.5);
});

test('a teleported ball reports no velocity from the jump', async () => {
  const world = await createWorld(1 / 60);
  for (let i = 0; i < 60; i++) world.step();
  const fallen = world.solids()[0].position;
  world.teleport();
  const [ball] = world.solids();
  assert.ok(ball.position[1] - fallen[1] > 1, 'the ball should have fallen before the jump');
  assert.deepEqual(ball.velocity, [0, 0, 0]);
});

test('a held body follows the pointer and keeps its speed when released', async () => {
  const world = await createWorld(1 / 60);
  for (let i = 0; i < 240; i++) world.step();

  // Aim at the ball's centre from 10 m away. The ray should hit the near side one radius
  // before it reaches the centre.
  const centre = world.solids()[0].position;
  const direction = [0.6, -0.8, 0];
  const eye = centre.map((value, i) => value - 10 * direction[i]);
  assert.ok(Math.abs(world.grab(eye, direction) - (10 - 0.36)) < 0.01);
  assert.ok(world.isHolding());
  world.drag([0, 1.5, 0]);
  for (let i = 0; i < 90; i++) world.step();

  // The target holds a point on the surface, so the centre should stay about 0.36 m away.
  const lifted = world.solids()[0].position;
  assert.ok(Math.abs(Math.hypot(lifted[0], lifted[1] - 1.5, lifted[2]) - 0.36) < 0.1, `${lifted}`);
  world.drag([0, 3.5, 0]);
  for (let i = 0; i < 8; i++) world.step();
  world.release();
  assert.ok(!world.isHolding());
  const thrown = world.solids()[0].velocity[1];
  assert.ok(thrown > 2);

  // After release, gravity reduces the upward velocity by 9.8 m/s² × 0.1 s = 0.98 m/s.
  world.drag([0, 0.5, 0]);
  for (let i = 0; i < 6; i++) world.step();
  assert.ok(Math.abs(world.solids()[0].velocity[1] - (thrown - 0.98)) < 0.05);
});

test('a hammer held by the end of its handle hangs still', async () => {
  const world = await createWorld(1 / 60);
  for (let i = 0; i < 240; i++) world.step();

  // Aim 0.4 m from the handle's centre towards the end opposite the head.
  const [handle, head] = world.solids().slice(-2);
  const along = handle.position.map((value, i) => value - head.position[i]);
  const end = handle.position.map((value, i) => value + (0.4 * along[i]) / Math.hypot(...along));
  assert.ok(world.grab([end[0], 5, end[2]], [0, -1, 0]) > 0);
  const target = [end[0], 1.8, end[2]];
  world.drag(target);
  let fastest = 0;

  // Give the hammer 20 seconds to stop swaying.
  for (let i = 0; i < 1200; i++) {
    world.step();
    fastest = Math.max(fastest, Math.hypot(...world.solids().at(-1).spin));
  }

  // Limit the peak spin. Once the hammer settles, the handle should be under the target and
  // the head lower than the handle.
  const [hanging, below] = world.solids().slice(-2);
  assert.ok(fastest < 15, `it spun at ${fastest} rad/s`);
  assert.ok(Math.hypot(...below.velocity) < 0.1, `it still moves at ${below.velocity}`);
  assert.ok(Math.hypot(hanging.position[0] - target[0], hanging.position[2] - target[2]) < 0.1);
  assert.ok(below.position[1] < hanging.position[1]);
});

test('a ball that just jumped cannot be grabbed at its old place', async () => {
  const world = await createWorld(1 / 60);
  for (let i = 0; i < 240; i++) world.step();
  const [x, , z] = world.solids()[0].position;
  world.teleport();
  world.grab([x, 5, z], [0, -1, 0]);
  assert.ok(!world.isHolding());

  // After one step, the ray should hit the ball at its new position.
  world.step();
  const [newX, , newZ] = world.solids()[0].position;
  assert.ok(world.grab([newX, 5, newZ], [0, -1, 0]) > 0);

  // Resetting the scene must release the ball.
  world.drop();
  assert.ok(!world.isHolding());
});

// Run the Rapier physics engine for the tumble demo and list its shapes for the GPU.

import RAPIER from './vendor/rapier/rapier.mjs';
import { velocityAt } from './scene_solids.mjs';

// Bodies stay inside a ring of invisible walls this many metres from the centre.
const WALLS = 4.5;
// Limits on how fast a held body follows the pointer, in metres per second.
const FASTEST_HOLD = 9;

// Describe each body by the shapes attached to it and where it starts. Each shape is a core
// box grown by `radius`, as in Gale's `Solid_3d`. Move it from the body's origin with `at`.
const ball = (radius) => ({ halfSize: [0, 0, 0], radius });
const capsule = (halfLength, radius) => ({ halfSize: [0, halfLength, 0], radius });
const box = (halfSize, radius = 0) => ({ halfSize, radius });

const BODIES = [
  { shapes: [ball(0.36)], start: [0.75, 2.4, 0.25] },
  { shapes: [box([0.27, 0.27, 0.27], 0.03)], start: [-1.6, 1.6, 0.9] },
  { shapes: [box([0.62, 0.04, 0.16], 0.02)], start: [2.1, 1.3, 0.2] },
  { shapes: [box([0.17, 0.42, 0.17], 0.02)], start: [-0.9, 2.5, -1.7] },
  { shapes: [box([0.26, 0.16, 0.34])], start: [1.3, 3.4, 1.3] },
  { shapes: [ball(0.24)], start: [-2.6, 2.1, -0.4] },
  { shapes: [ball(0.16)], start: [0.4, 3.1, 1.9] },
  { shapes: [capsule(0.36, 0.17)], start: [-0.4, 3.2, 1.5] },
  { shapes: [box([0.13, 0.13, 0.13], 0.02)], start: [1.9, 2.4, -1.3] },

  // A hammer. Its heavy head puts the centre of mass far from the middle of either shape.
  { shapes: [{ ...capsule(0.42, 0.045), density: 1 }, { ...box([0.22, 0.09, 0.09], 0.03), at: [0, 0.5, 0], density: 4 }], start: [0.2, 3.9, -0.7] },
];

const list = ({ x, y, z }) => [x, y, z];
const vector = ([x, y, z]) => ({ x, y, z });

// Return a unit quaternion that turns by `angle` radians around the unit vector `axis`.
function turned(axis, angle) {
  const [x, y, z] = axis.map((value) => value * Math.sin(angle / 2));
  return { x, y, z, w: Math.cos(angle / 2) };
}

// Rotate `[x, y, z]` by a unit quaternion.
function rotate({ x, y, z, w }, [a, b, c]) {
  const [s, t, u] = [2 * (y * c - z * b), 2 * (z * a - x * c), 2 * (x * b - y * a)];
  return [a + w * s + y * u - z * t, b + w * t + z * s - x * u, c + w * u + x * t - y * s];
}

const cross = ([a, b, c], [x, y, z]) => [b * z - c * y, c * x - a * z, a * y - b * x];

// Return the mass a body seems to have when pushed along `direction` at a point `lever` away
// from its centre of mass. A push at the end of a hammer also turns it, so the end moves as
// easily as a much lighter object.
function massAlong(body, lever, direction) {
  const size = Math.hypot(...direction);
  if (size === 0) return body.mass();
  const turn = cross(lever, direction.map((value) => value / size));
  const { m11, m12, m13, m22, m23, m33 } = body.effectiveWorldInvInertia();
  const [x, y, z] = turn;
  const spinning = m11 * x * x + m22 * y * y + m33 * z * z + 2 * (m12 * x * y + m13 * x * z + m23 * y * z);
  return 1 / (body.invMass() + spinning);
}

function colliderFor({ halfSize, radius, at = [0, 0, 0], density = 1 }) {
  const [x, y, z] = halfSize;
  let shape;
  if (x === 0 && z === 0) shape = y === 0 ? RAPIER.ColliderDesc.ball(radius) : RAPIER.ColliderDesc.capsule(y, radius);
  else shape = radius > 0 ? RAPIER.ColliderDesc.roundCuboid(x, y, z, radius) : RAPIER.ColliderDesc.cuboid(x, y, z);
  return shape.setTranslation(...at).setDensity(density).setFriction(0.7).setRestitution(0.25);
}

// Start the physics engine with every body in the air. Advance it by `step` seconds at a time.
export async function createWorld(step) {
  await RAPIER.init();
  const world = new RAPIER.World({ x: 0, y: -9.8, z: 0 });
  world.timestep = step;

  // Lay the ground with its top at y = 0 and surround the field with eight walls.
  const thick = 2;
  world.createCollider(RAPIER.ColliderDesc.cuboid(20, thick, 20).setTranslation(0, -thick, 0).setFriction(0.8));
  for (let i = 0; i < 8; i++) {
    const angle = (i * Math.PI) / 4;
    const away = WALLS + thick;
    world.createCollider(RAPIER.ColliderDesc.cuboid(thick, 10, 4)
      .setTranslation(away * Math.cos(angle), 10, away * Math.sin(angle))
      .setRotation(turned([0, 1, 0], -angle)));
  }

  // Sweep moving bodies along their path so a hard throw can't pass through the ground.
  const bodies = BODIES.map(({ shapes }) => {
    const body = world.createRigidBody(RAPIER.RigidBodyDesc.dynamic().setAngularDamping(0.5).setCcdEnabled(true));
    shapes.forEach((shape) => world.createCollider(colliderFor(shape), body));
    return { body, shapes };
  });

  // Put a body somewhere else at once, at rest or with the given spin. The new velocity is
  // the body's real one. It has nothing to do with the distance it jumped.
  function place(index, position, rotation = turned([0, 1, 0], 0), spin = [0, 0, 0]) {
    const { body } = bodies[index];
    body.setTranslation(vector(position), true);
    body.setRotation(rotation, true);
    body.setLinvel({ x: 0, y: 0, z: 0 }, true);
    body.setAngvel(vector(spin), true);
    hasJumped = true;
  }

  // Rapier's ray test sees a moved body at its old place until the next step.
  let hasJumped = false;
  let hold = null;
  const release = () => {
    hold?.body.setAngularDamping(0.5);
    hold = null;
  };

  // Pull the held point towards the pointer. Let go of the body to throw it.
  function pull() {
    const { body, spot, target } = hold;
    const now = rotate(body.rotation(), spot).map((value, i) => value + list(body.translation())[i]);
    const wanted = target.map((value, i) => 12 * (value - now[i]));
    const slow = Math.min(1, FASTEST_HOLD / Math.max(Math.hypot(...wanted), 1e-6));

    // Close half of the gap in speed each step, and hold the body up against gravity.
    const moving = list(body.velocityAtPoint(vector(now)));
    const gap = wanted.map((value, i) => slow * value - moving[i]);
    const lever = now.map((value, i) => value - list(body.worldCom())[i]);
    const push = gap.map((value) => 0.5 * massAlong(body, lever, gap) * value);
    push[1] += 9.8 * step * body.mass();
    body.applyImpulseAtPoint(vector(push), vector(now), true);
  }

  const engine = {
    count: BODIES.reduce((sum, { shapes }) => sum + shapes.length, 0),

    // Lift every body back to where it started and let it fall, turning as it goes.
    drop() {
      release();
      BODIES.forEach(({ start }, i) => {
        const lean = i * 2.4;
        place(i, start, turned([Math.cos(lean), 0, Math.sin(lean)], 0.7), [3 * Math.sin(lean), 1.5, 3 * Math.cos(lean)]);
      });
    },

    // Move the big ball straight to the top of the smoke, at rest.
    teleport() {
      if (hold?.body === bodies[0].body) release();
      place(0, BODIES[0].start);
    },

    // Take hold of the first body along a ray. Return the hit's distance as a multiple of
    // `direction`, or null if the ray misses every body. Right after `drop` or `teleport`,
    // nothing can be grabbed until the next step.
    grab(start, direction) {
      if (hasJumped) return null;

      // Look through the invisible walls.
      const ray = new RAPIER.Ray(vector(start), vector(direction));
      const hit = world.castRay(ray, 100, true, RAPIER.QueryFilterFlags.EXCLUDE_FIXED);
      if (!hit) return null;
      const body = hit.collider.parent();
      const target = start.map((value, i) => value + hit.timeOfImpact * direction[i]);
      const { x, y, z, w } = body.rotation();
      const spot = rotate({ x: -x, y: -y, z: -z, w }, target.map((value, i) => value - list(body.translation())[i]));
      hold = { body, spot, target };
      body.setAngularDamping(5);
      return hit.timeOfImpact;
    },

    // Move the held point towards `target`. Does nothing after `release`.
    drag(target) {
      if (hold) hold.target = target;
    },
    release,
    isHolding: () => hold !== null,

    // Advance the physics by one step.
    step() {
      if (hold) pull();
      world.step();
      hasJumped = false;
    },

    // Return every shape as it is now, ready for `packSolids`. A body made of several shapes
    // gives one entry for each.
    solids() {
      return bodies.flatMap(({ body, shapes }) => {
        // Rapier reports the velocity at the centre of mass.
        const motion = { velocity: list(body.linvel()), spin: list(body.angvel()), centreOfMass: list(body.worldCom()) };

        // Place each shape from its body. A Rapier collider stays behind until the next step
        // when its body teleports.
        const origin = list(body.translation());
        const rotation = body.rotation();
        const orientation = [rotation.x, rotation.y, rotation.z, rotation.w];
        return shapes.map(({ halfSize, radius, at = [0, 0, 0] }) => {
          const position = rotate(rotation, at).map((value, i) => origin[i] + value);
          return { position, orientation, halfSize, radius, velocity: velocityAt(position, motion), spin: motion.spin };
        });
      });
    },
  };
  engine.drop();
  return engine;
}

// Use Rapier to move the tumble demo's objects and prepare their shapes for the GPU.

import RAPIER from './vendor/rapier/rapier.mjs';
import { velocityAt } from './scene_solids.mjs';

// Distance in metres from the field centre to the inside face of each invisible wall.
const WALLS = 4.5;
// Maximum target speed for the point being dragged, in metres per second.
const FASTEST_HOLD = 9;

// Each body has a starting position and one or more shapes. Extend each core box by `radius`
// on all sides, as in Gale's `Solid_3d`. Use `at` for the shape's offset from the body's
// origin in metres.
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

  // The hammer's heavy head shifts the centre of mass towards the head and away from the
  // middle of the handle.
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

// Return the effective mass for a push along `direction`. The vector `lever` runs from the
// centre of mass to the point being pushed. A sideways push on a hammer handle also turns
// the hammer, so the handle moves more easily.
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

// Start all bodies in the air. Each physics update advances the world by `step` seconds.
export async function createWorld(step) {
  await RAPIER.init();
  const world = new RAPIER.World({ x: 0, y: -9.8, z: 0 });
  world.timestep = step;

  // Set the ground surface at y = 0 and enclose the field with eight walls.
  const thick = 2;
  world.createCollider(RAPIER.ColliderDesc.cuboid(20, thick, 20).setTranslation(0, -thick, 0).setFriction(0.8));
  for (let i = 0; i < 8; i++) {
    const angle = (i * Math.PI) / 4;
    const away = WALLS + thick;
    world.createCollider(RAPIER.ColliderDesc.cuboid(thick, 10, 4)
      .setTranslation(away * Math.cos(angle), 10, away * Math.sin(angle))
      .setRotation(turned([0, 1, 0], -angle)));
  }

  // Check for collisions along each body's path so fast throws are less likely to pass
  // through the ground.
  const bodies = BODIES.map(({ shapes }) => {
    const body = world.createRigidBody(RAPIER.RigidBodyDesc.dynamic().setAngularDamping(0.5).setCcdEnabled(true));
    shapes.forEach((shape) => world.createCollider(colliderFor(shape), body));
    return { body, shapes };
  });

  // Move the body instantly. Reset its linear velocity to zero and apply only the requested
  // spin so the jump adds no speed.
  function place(index, position, rotation = turned([0, 1, 0], 0), spin = [0, 0, 0]) {
    const { body } = bodies[index];
    body.setTranslation(vector(position), true);
    body.setRotation(rotation, true);
    body.setLinvel({ x: 0, y: 0, z: 0 }, true);
    body.setAngvel(vector(spin), true);
    hasJumped = true;
  }

  // After a jump, Rapier's ray test still sees the old position until the next step.
  let hasJumped = false;
  let hold = null;
  const release = () => {
    hold?.body.setAngularDamping(0.5);
    hold = null;
  };

  // Pull the grabbed point towards the pointer. Releasing it preserves the body's motion.
  function pull() {
    const { body, spot, target } = hold;
    const now = rotate(body.rotation(), spot).map((value, i) => value + list(body.translation())[i]);
    const wanted = target.map((value, i) => 12 * (value - now[i]));
    const slow = Math.min(1, FASTEST_HOLD / Math.max(Math.hypot(...wanted), 1e-6));

    // Aim to halve the velocity difference each step and offset the pull of gravity.
    const moving = list(body.velocityAtPoint(vector(now)));
    const gap = wanted.map((value, i) => slow * value - moving[i]);
    const lever = now.map((value, i) => value - list(body.worldCom())[i]);
    const push = gap.map((value) => 0.5 * massAlong(body, lever, gap) * value);
    push[1] += 9.8 * step * body.mass();
    body.applyImpulseAtPoint(vector(push), vector(now), true);
  }

  const engine = {
    count: BODIES.reduce((sum, { shapes }) => sum + shapes.length, 0),

    // Return every body to its starting position and give it a spin as it falls.
    drop() {
      release();
      BODIES.forEach(({ start }, i) => {
        const lean = i * 2.4;
        place(i, start, turned([Math.cos(lean), 0, Math.sin(lean)], 0.7), [3 * Math.sin(lean), 1.5, 3 * Math.cos(lean)]);
      });
    },

    // Return the large ball to its starting position above the smoke source, at rest.
    teleport() {
      if (hold?.body === bodies[0].body) release();
      place(0, BODIES[0].start);
    },

    // Grab the first movable body the ray hits. Multiply `direction` by the returned value
    // to get the offset from the start to the hit. A miss returns null. After `drop` or
    // `teleport`, grabs return null until the next step.
    grab(start, direction) {
      if (hasJumped) return null;

      // Ignore the fixed walls and ground when picking an object.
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

    // Pull the grabbed point towards `target` on subsequent steps. Ignore drags after
    // `release`.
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

    // Return the current shapes for `packSolids`. Each shape gets its own entry, even when
    // several belong to one body.
    solids() {
      return bodies.flatMap(({ body, shapes }) => {
        // Rapier gives the velocity at the centre of mass. Each shape needs the velocity at
        // its own centre.
        const motion = { velocity: list(body.linvel()), spin: list(body.angvel()), centreOfMass: list(body.worldCom()) };

        // Compute each shape's position from the body. After a teleport, Rapier updates the
        // attached collision shapes on the next step.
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

// Define the demo objects, build their surfaces and find the spot a user grabs.

import { limit } from './common.js';
import { add, dot } from './volume_view.js';

// Reserve this many group slots per object, matching `most_groups` in `soft_scene.wesl`.
const MOST_GROUPS = 5;
// Number of 32-bit values in `SoftShape`, including integer fields and padding.
const SHAPE_FLOATS = 20;
// Bytes per `RestPoint`, including its neighbour indices.
const REST_BYTES = 32;
// Number of floats in `GroupPose` including padding, and the position of `before` among them.
const POSE_FLOATS = 52;
const BEFORE_AT = 20;

// Set each object's size and starting position in metres. `halfSize` measures from
// the centre to each face. For a ball, set all three half-sizes to the radius.
// Extend the x axis and use several groups to make a worm that bends.
//
// `cells` gives the number of subdivisions along each axis. More subdivisions
// give a smoother surface. Keep each object within 1024 points and the number
// of entries equal to `objects` in `soft_scene.wesl`. See `SoftShape` there for
// the material and rotation settings.
export const SHAPES = [
  {
    name: 'jelly', halfSize: [0.29, 0.25, 0.29], radius: 0.07, cells: [12, 12, 12], groups: 1,
    softness: 0.034, clear: 1, colour: [0.80, 0.035, 0.05], start: [-0.75, 0.9, 0.15], turn: [0.25, 0.4, 0.15],
  },
  {
    name: 'ball', halfSize: [0.24, 0.24, 0.24], radius: 0.24, cells: [12, 12, 12], groups: 1,
    softness: 0.012, clear: 0.35, colour: [0.95, 0.42, 0.03], start: [0.05, 1.5, -0.2], turn: [0, 0, 0],
  },
  {
    name: 'cushion', halfSize: [0.40, 0.13, 0.40], radius: 0.13, cells: [16, 6, 16], groups: 1,
    softness: 0.022, clear: 0, colour: [0.10, 0.22, 0.50], start: [0.1, 0.45, -0.25], turn: [0, 0.5, 0.1],
  },
  {
    name: 'worm', halfSize: [0.72, 0.10, 0.10], radius: 0.10, cells: [36, 6, 6], groups: 5,
    softness: 0.018, clear: 1, colour: [0.16, 0.58, 0.05], start: [0.85, 1.0, 0.5], turn: [0.2, 0.9, 0.5],
  },
];

// Build a rounded box from surface points and triangles. `around` lists each
// point's neighbours anticlockwise as seen from outside, so the shader can
// tell which way the surface faces.
function roundedBox({ halfSize, radius, cells }) {
  const indexOf = new Map();
  const positions = [];
  const pointAt = (place) => {
    const key = place.join();
    if (!indexOf.has(key)) {
      // Round the edges by placing each point one radius from the inner box.
      const sharp = place.map((n, i) => halfSize[i] * ((2 * n) / cells[i] - 1));
      const inner = sharp.map((value, i) => limit(value, radius - halfSize[i], halfSize[i] - radius));
      const out = add(sharp, inner, -1);
      indexOf.set(key, positions.length);
      positions.push(add(inner, out, radius / Math.hypot(...out)));
    }
    return indexOf.get(key);
  };

  // Order each face's grid cells anticlockwise from outside the box.
  const squares = [];
  for (let axis = 0; axis < 3; axis++) {
    const [u, v] = [(axis + 1) % 3, (axis + 2) % 3];
    for (const side of [0, cells[axis]]) {
      for (let i = 0; i < cells[u]; i++) {
        for (let j = 0; j < cells[v]; j++) {
          const square = [[0, 0], [1, 0], [1, 1], [0, 1]].map(([a, b]) => {
            const place = [];
            place[axis] = side;
            place[u] = i + a;
            place[v] = j + b;
            return pointAt(place);
          });
          squares.push(side ? square : square.reverse());
        }
      }
    }
  }

  // Each cell links two neighbours of a point. Follow those links to form a ring,
  // repeating the last neighbour at corners that have only three.
  const steps = positions.map(() => new Map());
  for (const square of squares) {
    square.forEach((point, i) => steps[point].set(square[(i + 1) % 4], square[(i + 3) % 4]));
  }
  const around = steps.map((next) => {
    const ring = [next.keys().next().value];
    while (ring.length < next.size) ring.push(next.get(ring.at(-1)));
    while (ring.length < 4) ring.push(ring.at(-1));
    return ring;
  });
  return { positions, around, triangles: squares.flatMap(([a, b, c, d]) => [a, b, c, a, c, d]) };
}

// Upload the shapes, original points and triangle indices to the GPU. Use `count`
// to allocate space for moving points, `poseBytes` for each pose buffer and
// `indexCount` for the indexed draw.
export function createShapes(device) {
  const meshes = SHAPES.map(roundedBox);
  const count = meshes.reduce((sum, { positions }) => sum + positions.length, 0);
  const shapes = new ArrayBuffer(SHAPES.length * SHAPE_FLOATS * 4);
  const rest = new ArrayBuffer(count * REST_BYTES);
  const [shapeFloats, shapeIntegers] = [new Float32Array(shapes), new Uint32Array(shapes)];
  const [restFloats, restIntegers] = [new Float32Array(rest), new Uint32Array(rest)];

  let first = 0;
  const indices = [];
  meshes.forEach(({ positions, around, triangles }, object) => {
    const { halfSize, radius, start, softness, turn, colour, groups, clear } = SHAPES[object];
    if (positions.length > 1024) throw new Error(`The ${SHAPES[object].name} has more than 1024 points.`);
    const at = object * SHAPE_FLOATS;
    shapeFloats.set([...halfSize, radius, ...start, softness, ...turn], at);
    shapeIntegers[at + 11] = first;
    shapeFloats.set(colour, at + 12);
    shapeIntegers.set([positions.length, groups], at + 15);
    shapeFloats[at + 17] = clear;
    positions.forEach((position, i) => {
      restFloats.set(position, (first + i) * 8);
      restIntegers.set(around[i].map((n) => n + first), (first + i) * 8 + 4);
    });
    for (const n of triangles) indices.push(n + first);
    first += positions.length;
  });

  const filled = (label, data, usage) => {
    const buffer = device.createBuffer({ label, size: data.byteLength, usage: usage | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(buffer, 0, data);
    return buffer;
  };
  return {
    count,
    shapes: filled('shapes', shapes, GPUBufferUsage.UNIFORM),
    rest: filled('rest points', rest, GPUBufferUsage.STORAGE),
    indices: filled('indices', new Uint32Array(indices), GPUBufferUsage.INDEX),
    indexCount: indices.length,
    poseBytes: SHAPES.length * MOST_GROUPS * POSE_FLOATS * 4,
  };
}

// Return about how fast the fastest group moves in metres per second, including points up to a metre
// from its centre as it turns. `seconds` is the length of the step between the two stored poses. This
// misses a shape that only swells and shrinks, so wait a while before you treat it as still.
export function fastestGroup(poses, seconds) {
  const speeds = SHAPES.flatMap((shape, object) => Array.from({ length: shape.groups }, (_, group) => {
    const at = (object * MOST_GROUPS + group) * POSE_FLOATS;
    // Compare the centre and the three axes of the pose now and one step before.
    const moved = (offset) => Math.hypot(...[0, 1, 2].map((k) => poses[at + offset + k] - poses[at + BEFORE_AT + offset + k]));
    return (moved(0) + Math.max(moved(8), moved(12), moved(16))) / seconds;
  }));
  return Math.max(...speeds);
}

// Find the first rounded section under the pointer using a snapshot of the group
// poses. Return `null` on a miss. On a hit, `object` indexes `SHAPES`, `spot` is
// the grabbed position in the original shape and `gap` is the estimated distance
// to the surface in metres. The hit in the scene is `eye + depth * ray`.
export function pick(poses, eye, ray) {
  const parts = SHAPES.flatMap((shape, object) => Array.from({ length: shape.groups }, (_, group) => {
    const at = (object * MOST_GROUPS + group) * POSE_FLOATS;
    const three = (offset) => [...poses.subarray(at + offset, at + offset + 3)];
    // Split the inner box halfway between group centres, as in `group_part`.
    const reach = shape.halfSize[0] - shape.radius;
    const half = reach / Math.max(shape.groups - 1, 1);
    const middle = 2 * half * group - (shape.groups > 1 ? reach : 0);
    const ends = [Math.max(middle - half, -reach), Math.min(middle + half, reach)];
    return { shape, object, ends, centre: three(0), restCentre: three(4), axes: [three(8), three(12), three(16)] };
  }));

  // Advance by the nearest surface gap, converting metres to units of `ray`.
  let depth = 0;
  for (let i = 0; i < 100 && depth < 30; i++) {
    const point = add(eye, ray, depth);
    let nearest = { gap: Infinity };
    for (const { shape: { halfSize, radius }, object, ends, centre, restCentre, axes } of parts) {
      const offset = add(point, centre, -1);
      const spot = add(axes.map((axis) => dot(axis, offset)), restCentre);
      const inner = [
        limit(spot[0], ...ends),
        ...[1, 2].map((k) => limit(spot[k], radius - halfSize[k], halfSize[k] - radius)),
      ];
      const gap = Math.hypot(...add(spot, inner, -1)) - radius;
      if (gap < nearest.gap) nearest = { gap, object, spot, depth };
    }
    if (nearest.gap < 0.003) return nearest;
    depth += nearest.gap / Math.hypot(...ray);
  }
  return null;
}

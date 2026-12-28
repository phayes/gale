// Pack moving shapes into the bytes that Gale's `SceneSolids` reads from a storage buffer.

// The list starts with the number of shapes. The first shape starts at byte 16.
const HEADER_BYTES = 16;
const SOLID_BYTES = 80;

// Return the size in bytes of a buffer for up to `capacity` shapes. WebGPU needs room for at
// least one.
export function solidsBufferSize(capacity) {
  return HEADER_BYTES + SOLID_BYTES * Math.max(capacity, 1);
}

// Return the list as an `ArrayBuffer`, ready for `writeBuffer`.
//
// Give each shape's centre in `position`, its unit quaternion in `orientation` as
// `[x, y, z, w]`, half the size of its core box in `halfSize` and its rounding in `radius`.
// Give `velocity` at `position`, and `spin` in radians per second. See `Solid_3d`.
export function packSolids(solids) {
  const bytes = new ArrayBuffer(solidsBufferSize(solids.length));
  const view = new DataView(bytes);
  view.setUint32(0, solids.length, true);
  solids.forEach((solid, i) => {
    const start = HEADER_BYTES + SOLID_BYTES * i;
    const write = (at, values) => values.forEach((value, j) => view.setFloat32(start + at + 4 * j, value, true));
    write(0, solid.position);
    write(12, [solid.radius]);
    write(16, solid.orientation);
    write(32, solid.halfSize);
    write(48, solid.velocity);
    write(64, solid.spin);
  });
  return bytes;
}

// Return the velocity at `point` of a body that moves at `velocity` at its centre of mass and
// turns with `spin`. Use it to find a shape's velocity at its own centre.
export function velocityAt(point, { velocity, spin, centreOfMass }) {
  const [x, y, z] = point.map((value, i) => value - centreOfMass[i]);
  return [
    velocity[0] + spin[1] * z - spin[2] * y,
    velocity[1] + spin[2] * x - spin[0] * z,
    velocity[2] + spin[0] * y - spin[1] * x,
  ];
}

// Pack moving shapes into the storage buffer layout used by Gale's `SceneSolids`.

// Write the count at byte 0. The first 80-byte shape starts at byte 16.
const HEADER_BYTES = 16;
const SOLID_BYTES = 80;

// Return the buffer size in bytes for up to `capacity` shapes. Even an empty list needs 96
// bytes for the header and one shape.
export function solidsBufferSize(capacity) {
  return HEADER_BYTES + SOLID_BYTES * Math.max(capacity, 1);
}

// Return the shape list as an `ArrayBuffer` ready to upload with `writeBuffer`.
//
// Put the shape's centre in `position`. Supply a unit quaternion in `orientation` using
// `[x, y, z, w]` order. Set `halfSize` to half the core box's dimensions and `radius` to the
// distance added on all sides.
//
// Give `velocity` at `position` in length units per second and `spin` in radians per second.
// See `Solid_3d` for the shape conventions.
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

// Return the body's velocity at `point`. Start with `velocity` at the centre of mass and add
// the motion due to `spin`. Use this for shapes whose centres move around the centre of
// mass.
export function velocityAt(point, { velocity, spin, centreOfMass }) {
  const [x, y, z] = point.map((value, i) => value - centreOfMass[i]);
  return [
    velocity[0] + spin[1] * z - spin[2] * y,
    velocity[1] + spin[2] * x - spin[0] * z,
    velocity[2] + spin[0] * y - spin[1] * x,
  ];
}

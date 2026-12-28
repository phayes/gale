//! Pack moving shapes from your game into a GPU buffer for Gale's effects.
//!
//! Grass, leaves and smoke can all react to the same shapes, such as a player or a moving
//! crate. You can use any physics engine and graphics library.
//!
//! Refill a [`SceneSolids`] each frame and write its bytes to a storage buffer.
//!
//! ```
//! use gale_host::{SceneSolids, Solid3d};
//!
//! const UPRIGHT: [f32; 4] = [0.0, 0.0, 0.0, 1.0];
//!
//! let mut scene = SceneSolids::new();
//!
//! // Each frame, replace the shapes with the latest ones. This player runs along x at 4 m/s.
//! scene.clear();
//! let player = [2.0, 0.9, 0.0];
//! scene.push(
//!     Solid3d::capsule(player, UPRIGHT, 0.6, 0.3)
//!         .with_motion([4.0, 0.0, 0.0], [0.0; 3], player),
//! );
//! scene.push(Solid3d::cuboid([5.0, 0.5, 1.0], UPRIGHT, [0.5; 3]));
//!
//! // With wgpu: queue.write_buffer(&scene_buffer, 0, scene.as_bytes());
//! assert_eq!(scene.as_bytes().len(), 16 + 2 * 80);
//! ```
//!
//! Read the list in your shader with `gale_gpu::host::scene`. For a custom buffer layout,
//! [`Solid3d`] matches `Solid_3d` in `gale_gpu::collision::solid`. You can copy individual
//! shapes with `bytemuck`.
//!
//! Use the same unit for all lengths. Measure time in seconds and angles in radians. Use
//! right-handed coordinates and supply quaternions in x, y, z, w order.

use bytemuck::{Pod, Zeroable};

/// A ball, capsule or box with its position, orientation and motion at one instant.
///
/// Each constructor starts with a box called the core and extends it by `radius` in every
/// direction. A ball has a point for its core. A capsule has a line segment.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct Solid3d {
    /// Position of the shape's centre in scene coordinates.
    pub position: [f32; 3],
    /// Distance from the core to the surface. Must be zero or greater.
    pub radius: f32,
    /// A unit quaternion that rotates the shape's axes into scene coordinates.
    pub orientation: [f32; 4],
    /// Half the core's size along each of the shape's axes. Each component must be
    /// nonnegative.
    pub half_size: [f32; 3],
    unused_0: u32,
    /// Velocity at `position` in length units per second. If your engine gives the velocity
    /// at the centre of mass, [`with_motion`](Self::with_motion) converts it for you.
    pub velocity: [f32; 3],
    unused_1: u32,
    /// Rotation axis in scene coordinates. The vector's length gives the speed in radians
    /// per second. Point your right thumb along the vector. Your fingers curl in the
    /// direction of rotation.
    pub spin: [f32; 3],
    unused_2: u32,
}

impl Solid3d {
    /// Creates a stationary ball with the given centre and nonnegative radius.
    pub fn sphere(position: [f32; 3], radius: f32) -> Self {
        Self::rounded_cuboid(position, [0.0, 0.0, 0.0, 1.0], [0.0; 3], radius)
    }

    /// Creates a stationary capsule along its own y axis. Give half the length of the
    /// straight section as `half_length`. Including the two rounded caps, the total length
    /// is `2 * (half_length + radius)`. Both dimensions must be nonnegative.
    pub fn capsule(
        position: [f32; 3],
        orientation: [f32; 4],
        half_length: f32,
        radius: f32,
    ) -> Self {
        Self::rounded_cuboid(position, orientation, [0.0, half_length, 0.0], radius)
    }

    /// Creates a stationary box with sharp edges. Give half the size along each of its axes.
    pub fn cuboid(position: [f32; 3], orientation: [f32; 4], half_size: [f32; 3]) -> Self {
        Self::rounded_cuboid(position, orientation, half_size, 0.0)
    }

    /// Creates a stationary box with rounded edges. Set `half_size` to half the core's size
    /// along each axis, excluding the rounding. The surface reaches `half_size + radius`
    /// from the centre along each axis.
    pub fn rounded_cuboid(
        position: [f32; 3],
        orientation: [f32; 4],
        half_size: [f32; 3],
        radius: f32,
    ) -> Self {
        Self {
            position,
            radius,
            orientation,
            half_size,
            ..Self::zeroed()
        }
    }

    /// Returns the shape with the velocity and spin it has as part of a moving body.
    ///
    /// Pass the position and velocity of the body's centre of mass in scene coordinates.
    /// Give the velocity in length units per second and the spin in radians per second. If
    /// the shape's centre is offset, its velocity includes the motion around the centre of
    /// mass.
    ///
    /// If a body has several shapes, call this for each of them with the same arguments.
    ///
    /// After a teleport, pass the velocity the body should have after the jump. Computing
    /// speed from the jump distance can make the body knock nearby objects away.
    #[must_use]
    pub fn with_motion(
        mut self,
        velocity: [f32; 3],
        spin: [f32; 3],
        centre_of_mass: [f32; 3],
    ) -> Self {
        // Spin adds a sideways velocity equal to the cross product of spin and the offset
        // from the centre of mass.
        let [x, y, z] = std::array::from_fn(|i| self.position[i] - centre_of_mass[i]);
        self.velocity = [
            velocity[0] + spin[1] * z - spin[2] * y,
            velocity[1] + spin[2] * x - spin[0] * z,
            velocity[2] + spin[0] * y - spin[1] * x,
        ];
        self.spin = spin;
        self
    }
}

/// Header size in bytes. The first `u32` stores the shape count.
const HEADER: usize = 16;

/// A list of shapes ready to upload as `SceneSolids` in `gale_gpu::host::scene`.
///
/// Clear and refill the same list each frame to reuse its memory.
#[derive(Clone, Debug)]
pub struct SceneSolids {
    /// WebGPU requires space for the header and at least one shape, even when the count is
    /// zero.
    bytes: Vec<u8>,
    count: usize,
}

impl SceneSolids {
    /// Creates an empty list.
    pub fn new() -> Self {
        Self {
            bytes: vec![0; Self::buffer_size(0)],
            count: 0,
        }
    }

    /// Returns the buffer size in bytes for up to `capacity` shapes. Allow 16 bytes for the
    /// header and 80 bytes per shape, with a minimum of 96 bytes even for an empty list.
    pub const fn buffer_size(capacity: usize) -> usize {
        let capacity = if capacity == 0 { 1 } else { capacity };
        HEADER + capacity * size_of::<Solid3d>()
    }

    /// Removes every shape and keeps the memory for the next frame.
    pub fn clear(&mut self) {
        self.bytes.truncate(Self::buffer_size(0));
        self.set_count(0);
    }

    /// Adds a shape to the end of the list.
    ///
    /// # Panics
    ///
    /// Panics if the list already holds `u32::MAX` shapes.
    pub fn push(&mut self, solid: Solid3d) {
        self.bytes
            .truncate(HEADER + self.count * size_of::<Solid3d>());
        self.bytes.extend_from_slice(bytemuck::bytes_of(&solid));
        self.set_count(self.count + 1);
    }

    /// Returns the number of shapes.
    pub fn len(&self) -> usize {
        self.count
    }

    /// Returns whether the list has no shapes.
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Returns the bytes to write at the start of the storage buffer. An empty list still
    /// supplies the 96 bytes the shader requires.
    ///
    /// Upload an empty list too. Its zero count stops effects from reacting to last frame's
    /// shapes.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    fn set_count(&mut self, count: usize) {
        let stored = u32::try_from(count).expect("the list holds at most u32::MAX shapes");
        self.bytes[..4].copy_from_slice(bytemuck::bytes_of(&stored));
        self.count = count;
    }
}

impl Default for SceneSolids {
    fn default() -> Self {
        Self::new()
    }
}

impl Extend<Solid3d> for SceneSolids {
    fn extend<T: IntoIterator<Item = Solid3d>>(&mut self, solids: T) {
        solids.into_iter().for_each(|solid| self.push(solid));
    }
}

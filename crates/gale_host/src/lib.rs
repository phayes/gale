//! Send moving shapes from your game to Gale's effects.
//!
//! Your physics engine moves the player, vehicles and crates. This crate packs their shapes
//! into bytes for the GPU, where grass, leaves and smoke react to them. It works with any
//! physics engine and any graphics library.
//!
//! Build a [`SceneSolids`] each frame and write its bytes to a storage buffer:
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
//! In your shader, read the buffer with `gale_gpu::host::scene`. If you prefer your own buffer
//! layout, [`Solid3d`] matches `Solid_3d` in `gale_gpu::collision::solid` and can be copied into
//! any buffer with `bytemuck`.
//!
//! Use one unit of length throughout, seconds and radians. Coordinates are right-handed.
//! Quaternions are in x, y, z, w order.

use bytemuck::{Pod, Zeroable};

/// A ball, capsule or box and how it moves at one instant.
///
/// Every shape is a box, the core, grown by `radius` in every direction. Growing it rounds its
/// edges and corners. The constructors set this up for each kind of shape.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct Solid3d {
    /// Centre of the shape in the scene.
    pub position: [f32; 3],
    /// How far the shape extends beyond its core. Must be nonnegative.
    pub radius: f32,
    /// A unit quaternion that rotates vectors from the shape's axes to the scene's axes.
    pub orientation: [f32; 4],
    /// Half the size of the core along each of the shape's axes. Must be nonnegative.
    pub half_size: [f32; 3],
    unused_0: u32,
    /// Velocity at `position`, per second. For a spinning body, this can differ from the
    /// velocity at its centre of mass. [`with_motion`](Self::with_motion) converts it for you.
    pub velocity: [f32; 3],
    unused_1: u32,
    /// Points along the rotation axis in the scene. Its length is the speed in radians per
    /// second. Point your right thumb along it and your fingers curl the way the shape turns.
    pub spin: [f32; 3],
    unused_2: u32,
}

impl Solid3d {
    /// Creates a ball at rest.
    pub fn sphere(position: [f32; 3], radius: f32) -> Self {
        Self::rounded_cuboid(position, [0.0, 0.0, 0.0, 1.0], [0.0; 3], radius)
    }

    /// Creates a capsule at rest: a cylinder along the shape's y axis with a rounded cap on
    /// each end. The caps are not part of `half_length`, so the whole capsule is
    /// `2 * (half_length + radius)` long.
    pub fn capsule(
        position: [f32; 3],
        orientation: [f32; 4],
        half_length: f32,
        radius: f32,
    ) -> Self {
        Self::rounded_cuboid(position, orientation, [0.0, half_length, 0.0], radius)
    }

    /// Creates a box with sharp edges at rest. Give half its size along each axis.
    pub fn cuboid(position: [f32; 3], orientation: [f32; 4], half_size: [f32; 3]) -> Self {
        Self::rounded_cuboid(position, orientation, half_size, 0.0)
    }

    /// Creates a box with rounded edges at rest. The rounding is not part of `half_size`, so
    /// the whole box reaches `half_size + radius` from its centre along each axis.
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

    /// Sets the shape moving with a body.
    ///
    /// Pass the velocity at the body's centre of mass and its spin, as most physics engines
    /// report them, and the position of the centre of mass in the scene. A shape away from the
    /// centre of mass swings around it, and this adds that motion to its velocity.
    ///
    /// If a body has several shapes, call this for each of them with the same arguments.
    ///
    /// After moving a body by hand, such as teleporting it, pass the velocity it should have
    /// afterwards. Don't work it out from the distance it jumped, or it will fling away
    /// everything it touches.
    #[must_use]
    pub fn with_motion(
        mut self,
        velocity: [f32; 3],
        spin: [f32; 3],
        centre_of_mass: [f32; 3],
    ) -> Self {
        // Add the cross product of the spin and the offset from the centre of mass.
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

/// Bytes before the first shape. The number of shapes comes first, as a `u32`.
const HEADER: usize = 16;

/// A list of shapes, laid out as `SceneSolids` in `gale_gpu::host::scene`.
///
/// Keep one list and refill it each frame, so it reuses its memory.
#[derive(Clone, Debug)]
pub struct SceneSolids {
    /// The header, then the shapes. There is always room for one shape, since WebGPU refuses
    /// a smaller binding.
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

    /// Returns the size in bytes of a buffer that holds up to `capacity` shapes. The buffer may
    /// be larger than the current list.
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
    /// returns 96 bytes, the smallest buffer the shader accepts.
    ///
    /// Write these bytes even when the list is empty, or effects keep reacting to the shapes
    /// from the last frame.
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

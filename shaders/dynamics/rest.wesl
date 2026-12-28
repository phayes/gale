//! Skip simulation steps for objects that have stopped moving and wake them when something changes.
//!
//! Group parts that move together, such as the points of a rope or the cells in a patch of water.
//! Store the last step when any part of the group moved. Call `rest_phase` to decide whether to
//! update the group, bring it to a stop or skip it. A sleeping group needs no writes.
//!
//! ```wesl
//! import gale_gpu::dynamics::rest::{rest_asleep, rest_phase, rest_settling};
//!
//! @group(0) @binding(0) var<uniform> step: u32;
//! @group(0) @binding(1) var<storage, read_write> last_moved: array<atomic<u32>>;
//! @group(0) @binding(2) var<storage, read_write> speeds: array<f32>;
//!
//! // Slow each of 64 wheels down. They rest together, 30 steps after the last one stops.
//! @compute @workgroup_size(64)
//! fn turn_wheels(@builtin(workgroup_id) group: vec3u, @builtin(global_invocation_id) id: vec3u) {
//!     let phase = rest_phase(step, atomicLoad(&last_moved[group.x]), 30u);
//!     if phase == rest_asleep {
//!         return;
//!     }
//!     if phase == rest_settling {
//!         speeds[id.x] = 0.0;
//!         return;
//!     }
//!     speeds[id.x] *= 0.98;
//!     if abs(speeds[id.x]) > 0.01 {
//!         atomicStore(&last_moved[group.x], step);
//!     }
//! }
//! ```
//!
//! Start the step counter at `rest_steps_before_start`. Initialize `last_moved` to zero for groups
//! that start asleep or to the first step number for groups that start awake.
//!
//! ### Wake a group
//!
//! To wake a group, write the current step to `last_moved` before or during that step. Check for
//! these events.
//!
//! - **A nearby shape moves.** Use `gale_gpu::collision::solid::solid_disturbs_3d` to detect shapes
//!   approaching or leaving. If you delete or teleport a shape, wake groups near its old position
//!   yourself.
//! - **A neighbouring tile moves.** A wave can cross a tile boundary. Pass the most recent movement
//!   step among the tile and its eight neighbours to `rest_phase`. Keep each tile's own record
//!   unchanged so one moving tile doesn't wake the entire grid.
//! - **The wind changes.** Save the wind when the group falls asleep. Wake it when the difference
//!   would visibly move the group.
//! - **The application changes the scene.** Wake affected groups when the player jumps, cuts a rope
//!   or changes a setting such as stiffness.
//!
//! ### Choose a speed threshold and a waiting time
//!
//! Record movement when speed exceeds the smallest motion you can see. From a few metres away, try
//! 1 cm/s and set `patience` to the number of steps in half a second. Lower the threshold if
//! objects freeze visibly. Raise it if small vibrations keep them awake.
//!
//! A pendulum pauses as it reverses direction. Wait longer than that pause or check how far the
//! pendulum is from its resting position. The same applies to waves.
//!
//! ### Ropes, cloth and soft objects
//!
//! The `rope`, `cloth`, `soft_body` and `rigged_tree` effects in `gale_gpu::effects` require the
//! whole workgroup to take the same branch. Have one invocation choose the phase and share it with
//! the others.
//!
//! ```wesl
//! import gale_gpu::dynamics::rest::{rest_asleep, rest_phase};
//!
//! @group(0) @binding(0) var<uniform> step: u32;
//! @group(0) @binding(1) var<storage, read_write> last_moved: array<atomic<u32>>;
//!
//! var<workgroup> shared_phase: u32;
//!
//! @compute @workgroup_size(32)
//! fn step_ropes(@builtin(workgroup_id) rope: vec3u, @builtin(local_invocation_index) lane: u32) {
//!     if lane == 0u {
//!         shared_phase = rest_phase(step, atomicLoad(&last_moved[rope.x]), 30u);
//!     }
//!     let phase = workgroupUniformLoad(&shared_phase);
//!     if phase == rest_asleep {
//!         return;
//!     }
//!     // Settle or solve the rope here.
//! }
//! ```
//!
//! Objects that touch or are tied together can wake each other by sharing one `last_moved` value.
//!
//! ### Grids
//!
//! For water, sand and snow, try tiles of 8 × 8 cells. Before each step, run a separate pass to
//! check neighbouring tiles and choose a phase for each tile. Each cell then reads only its own
//! tile's phase.
//!
//! If you alternate between two buffers, both must agree before you skip a tile. During each of the
//! `rest_settling_steps` settling steps, copy the tile to the output buffer with its motion set to
//! zero.
//!
//! ### What it saves
//!
//! Times in microseconds on an Apple M1 Max, including a small pass that counts the steps:
//!
//! | | Moving | At rest |
//! |---|---:|---:|
//! | 256 ropes of 32 points | 32 | 5 |
//! | 64 flags of 512 points | 311 | 7 |
//! | Water, 256 × 256 cells | 6 | 9 |
//! | Water, 1024 × 1024 cells | 33 | 23 |
//! | Sand, 256 × 256 cells | 30 | 15 |
//! | Sand, 1024 × 1024 cells | 268 | 56 |
//!
//! Each dispatch cost about 3 microseconds on this device. For a small pond the extra tile checks
//! cost more than updating the water. Periodically read the most recent movement step back to the
//! CPU. When the entire pond sleeps, stop scheduling updates until it wakes.
//!
//! For very large grids, you can build a list of awake groups and let the GPU dispatch just those
//! groups. The browser's size check for this indirect dispatch took about 7 microseconds, so only
//! the largest grids benefited.

/// Update the group normally, including while it waits to settle.
public const rest_awake = 0u;
/// Store the group with zero velocities and skip the normal update.
public const rest_settling = 1u;
/// Skip the group entirely. Its stored state is ready to reuse.
public const rest_asleep = 2u;

/// Number of settling steps. This gives both alternating buffers time to store the stopped state,
/// even with two movement records per group.
public const rest_settling_steps = 4u;

/// Start counting here so a zero in `last_moved` puts the group to sleep for any positive
/// supported value of `patience`.
public const rest_steps_before_start = 0x10000u;

/// Returns the group's phase for this step, one of `rest_awake`, `rest_settling` or `rest_asleep`.
///
/// - `step` is the number of the current step. It must go up by one each step.
/// - `last_moved` is the step in which the group last moved.
/// - `patience` keeps the group awake for 1 to 65,000 steps after its last movement. Set it to 0 to
///   keep the group awake indefinitely.
///
/// Step numbers can wrap around the `u32` limit. After 2^32 steps without movement (over a year at
/// 120 steps per second), the counter reaches `last_moved` again and wakes the group.
@must_use
public fn rest_phase(step: u32, last_moved: u32, patience: u32) -> u32 {
    let still = step - last_moved;
    if patience == 0u || still <= patience {
        return rest_awake;
    }
    return select(rest_asleep, rest_settling, still <= patience + rest_settling_steps);
}

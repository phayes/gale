//! Let things that have stopped moving cost almost nothing until something disturbs them.
//!
//! Split your effect into groups that rest and wake together: a whole rope, sheet or soft
//! object, or a tile of a grid. For each group, store one number, the step in which it last
//! moved. `rest_phase` then tells you whether to update the group, settle it or skip it. A
//! skipped group needs no writes at all, not even to its own number.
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
//! Number the steps from `rest_steps_before_start` upwards. A buffer of zeros then means that
//! everything is asleep. To start awake, fill it with the number of the first step.
//!
//! ### Wake a group
//!
//! Set its number to the current step, before the step or in it. Do this for anything that can
//! set the group in motion:
//!
//! - **A moving shape nearby.** Use `gale_gpu::collision::solid::solid_disturbs_3d`. It covers
//!   shapes that arrive and shapes that leave. When you delete or teleport a shape, wake what
//!   was around it yourself.
//! - **An active neighbour.** Tiles of a grid pass motion on to each other. As `last_moved`, use
//!   the latest step in which the tile or any of the eight around it moved. Leave the numbers
//!   of the tiles as they are, or the waking would spread across the whole grid.
//! - **A change of wind.** Store the wind at which the group fell asleep. Wake it if the wind
//!   now differs by more than a gust you would notice.
//! - **A command or a new setting**, such as a jump, a cut rope or a different stiffness.
//!
//! ### Choose the speed and the time
//!
//! Compare speeds with the smallest movement you can see. For something seen from a few metres
//! away, start with 1 cm/s and half a second. If things freeze visibly, lower the speed. If they
//! never rest, raise it, since most solvers keep trembling a little.
//!
//! A pendulum or a wave stands still for a moment when it turns around. Make the time longer than
//! that moment, or also compare how far the thing is from its place of rest.
//!
//! ### Ropes, cloth and soft objects
//!
//! `rope`, `cloth`, `soft_body` and `rigged_tree` in `gale_gpu::effects` work together as a
//! workgroup, so all invocations must take the same branch. Let one of them find the phase and
//! hand it to the others:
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
//! Objects that touch or are tied to each other must also wake each other. The simplest way is to
//! let them share one number.
//!
//! ### Grids
//!
//! Tiles of 8 × 8 cells work well for water, sand and snow. Find the phase of every tile in a
//! small pass of its own before the step, since tiles have to check their neighbours. Then every
//! cell only reads the phase of its tile.
//!
//! Grids usually read one buffer and write the other. A tile may only be skipped once both
//! hold the same values. The settling phase lasts `rest_settling_steps` steps for this reason.
//! Copy the old cells to the new buffer in that phase, with their motion set to zero.
//!
//! ### What it saves
//!
//! Times in microseconds on an Apple M1 Max, including a small pass that counts the steps:
//!
//! | | Moving | At rest |
//! |---|---:|---:|
//! | 256 ropes of 32 points | 32 | 5 |
//! | 64 flags of 512 points | 311 | 7 |
//! | Water, 1024 × 1024 cells | 56 | 24 |
//! | Sand, 256 × 256 cells | 38 | 16 |
//! | Sand, 1024 × 1024 cells | 375 | 61 |
//!
//! Every dispatch costs about 3 microseconds here, however little it does. A single small pond
//! gains nothing from tiles. Instead, copy the largest number back to the CPU now and then. When
//! everything rests, stop recording the effect until something wakes it.
//!
//! An indirect dispatch over a list of awake groups avoids starting the others. Browsers check
//! its size first, which took about 7 microseconds here. It paid off only for the largest grids:
//! 33 instead of 61 microseconds for the sand with 1024 × 1024 cells.

/// The group moves. Update it as usual.
public const rest_awake = 0u;
/// The group has stopped. Set its velocities to zero and store it, without updating it.
public const rest_settling = 1u;
/// The group is stored as it should be. Skip it.
public const rest_asleep = 2u;

/// Number of steps in the settling phase. It is enough to write each of two alternating buffers
/// at least once, also with two numbers per group.
public const rest_settling_steps = 4u;

/// Start counting steps here so that a last movement in step 0 is long past.
public const rest_steps_before_start = 0x10000u;

/// Returns `rest_awake`, `rest_settling` or `rest_asleep`.
///
/// - `step` is the number of the current step. It must go up by one each step.
/// - `last_moved` is the step in which the group last moved.
/// - `patience` is the number of still steps before the group settles, from 1 to 65,000. With 0
///   the group never rests.
///
/// The numbers may wrap around at the end of the range of `u32`. A group that sleeps for more
/// than 2^32 steps, over a year at 120 steps per second, wakes once by mistake.
@must_use
public fn rest_phase(step: u32, last_moved: u32, patience: u32) -> u32 {
    let still = step - last_moved;
    if patience == 0u || still <= patience {
        return rest_awake;
    }
    return select(rest_asleep, rest_settling, still <= patience + rest_settling_steps);
}

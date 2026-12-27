# Design: sharper curls in smoke and mist

Status: proposed. Nothing is built. It extends the
[3D grid solver](https://github.com/phayes/gale/blob/master/docs/design/smoke_solver.md),
`solvers::gas`.

## Summary

- **Problem:** `solvers::gas` blurs the air every time it moves it. A slow object leaves a smooth track in
  mist instead of a trail of curls.
- **Proposal:** add one pass after `move` that works out how much the move blurred the air and
  puts it back. This is the MacCormack method, with limits that keep it stable.
- **Result in a 2D CPU test:** behind a cylinder about as wide as a person, the sideways flow grew from
  6% to 66% of the object's speed, and a regular trail of eddies appeared. It stayed stable at
  every speed tried.
- **Cost:** one more pass and one more velocity texture. Sharpening the smoke or mist itself is a separate
  choice that needs another texture.
- **New functions:** two in Gale, one in Nibe.

The test is 2D, so the first step is to try the pass in the demos before settling the API.

## Why the wake is smooth

To move the air, `gas_move_velocity` looks back to where the air came from and blends the nearest
stored values. That point rarely falls exactly on a stored value, so each step averages neighbours.
Sixty small averages a second act like thick syrup.

This is how much of a ripple is left after air carries it 20 cells, at 0.2 cells per step:

| Width of the ripple | Now | MacCormack | Clamped cubic |
|---|---|---|---|
| 4 cells | 0% | 1% | 0% |
| 8 cells | 1% | 43% | 39% |
| 16 cells | 29% | 90% | 91% |

The figure in the mist demo is 5.6 cells wide, so its eddies fall in the range that is lost.

`gas_swirl` can't replace them. It strengthens whatever rotation is left, and favours the smallest scale.
In the mist demo it turned rounding errors into ripples, and strong settings broke the wake
into noise the size of a cell.

## Options

A cylinder 5.6 cells wide crossed still air at 0.2 cells per step (1.5 m/s with cells of 1/8 m), in a
grid that followed it. The test used the demos' wall rules, 4 pressure sweeps and
filter weights rounded to 1/256.

| Method | Sideways flow | Fastest air | Worst cell | Eddies |
|---|---|---|---|---|
| Now | 0.06 | 1.5 | 0.09% | Wavy track |
| Now, with a swirl of 2 | 0.31 | 2.3 | 0.08% | Irregular, spin gathers in single cells |
| **MacCormack, clamped** | **0.66** | **1.9** | **0.07%** | **Regular trail** |
| Catmull-Rom filter, clamped | 0.65 | 1.9 | 0.07% | Regular trail |

Sideways flow is the typical variation of the sideways speed three widths behind the object. It and the
fastest air are multiples of the object's speed. "Worst cell" is the net outflow left in the worst
cell, as a share of its volume per step.

The two sharp methods look alike. They differ in cost:

| | Now | MacCormack | Catmull-Rom |
|---|---|---|---|
| Passes to move the gas | 1 | 2 | 1 |
| Extra velocity textures | 0 | 1 | 0 |
| Filtered reads per cell, air only | 9 | 18 | 87 |
| Direct reads per cell, air only | 1 | 26 | 25 |

**Choose MacCormack.** `sample_catmull_rom_3d` takes 27 filtered reads for each of the three velocity
components. In an earlier trial, using it for smoke alone more than doubled the time of the `move` pass and
combed the smoke into vertical streaks.

MacCormack also held up at higher speeds:

| Cells per step | Sideways flow now | With MacCormack | Fastest air with MacCormack |
|---|---|---|---|
| 0.2 | 0.06 | 0.66 | 1.9 |
| 0.53 | 0.11 | 0.49 | 1.7 |
| 1.5 | 0.05 | 0.16 | 1.4 |

## How it works

For each face:

1. `move` carries the old velocity forwards, as now. Call the result `moved`.
2. Carry `moved` back again, by reading it where the air would go next.
3. Without blur, this would give the old velocity again. Half of the difference is the
   estimated blur of a single move. Add it to `moved`.
4. Limit the result to the lowest and highest of the eight old values that `move` blended.

Step 4 matters. Without it the correction can overshoot and grow. With it, no component ever
leaves the range it had before, just like today.

## Passes and textures

`sharpen` goes between `move` and `spin`. It reads the old and the moved velocity and writes a third
texture, because no pass can write a texture that it reads.

| | Smoke demo, 64 × 96 × 64 | Mist demo, 128 × 16 × 128 |
|---|---|---|
| Extra memory for the air | 3.1 MB | 2.1 MB |
| Extra memory if the gas is sharpened too | 3.1 MB | 2.1 MB |

`sharpen` makes about as many filtered reads as `move`, plus 25 direct ones. `move` takes 0.08 ms of
the smoke demo's 0.92 ms step on an Apple M1 Max. Expect 0.1 to 0.2 ms more. This is an estimate and
has to be measured on an idle machine.

If the wakes then look right without `gas_swirl`, the demos can drop the `spin` pass and its texture.
That would pay back some of the cost.

## Air first, gas as a choice

Sharpening only the air already gives the whole trail of eddies, because smoke doesn't steer the
flow in this test. Sharpening the gas as well keeps thin sheets of smoke thin: the steepest
change between neighbouring cells was 0.42, against 0.12.

Start with the air. Sharp gas costs another texture and may show the grid as jagged edges, which
the demos' fine curls partly hide. Compare both by eye before adding it to a demo.

## Edges, walls and a moving grid

- **Outside air:** keep the plain result on every face that `move` sets to the wind.
- **Walls:** use the correction there too. Leaving it out next to the object changed the sideways flow by
  less than 2%.
- **A grid that follows the player:** the moved velocity is stored at the cell's new place and the old
  one at its previous place. The function therefore takes both cells. Cells that just entered the grid
  keep the plain result.

## Functions

### Nibe

- `linear_sample_bounds_3d(tex, texel, level)`: the lowest and highest of the eight texels that a
  linear filter blends at a point, for each channel. It keeps a sharpened value within the range
  of its neighbours.

### Gale, in `solvers::gas`

```wesl
// Velocities through the low faces of `cell`, with the blur of `gas_move_velocity` undone.
// `moved` holds the output of that pass. `old_cell` is where `cell` was in `velocity`.
// The two are the same unless the grid moves.
gas_sharpen_velocity(
    velocity: texture_3d<f32>,
    moved: texture_3d<f32>,
    smooth_sampler: sampler,
    cell: vec3u,
    old_cell: vec3u,
    spacing: f32,
    dt: f32,
) -> vec3f

// The same for smoke and heating at the cell centre.
gas_sharpen(
    velocity: texture_3d<f32>,
    gas: texture_3d<f32>,
    moved_gas: texture_3d<f32>,
    smooth_sampler: sampler,
    cell: vec3u,
    old_cell: vec3u,
    spacing: f32,
    dt: f32,
) -> vec4f
```

Both are optional. Existing passes keep working without them.

## Tests

| Check | Independent expectation |
|---|---|
| Even flow | Air that moves everywhere at the same speed keeps that speed exactly |
| Narrow ripple carried along | Keeps close to 43% after 100 steps, and 1% without the pass |
| Sharp step in the velocity | No value leaves the range it had before. Fails without the limit |
| Moving grid | Matches the same flow in a grid that stays put. Fails if the cells are swapped |
| Air entering a high side | No runaway air, as in the existing tests of the grid's edges |

## Order of work

1. Try `sharpen` in the mist demo, with the functions in the demo's own shader. Look for a trail of curls
   in 3D, and check the worst cell and a long run in strong wind.
2. Do the same in the smoke demo. Lower or remove `gas_swirl` in both.
3. Measure both demos on an idle machine. Stop here if the gain isn't worth the time.
4. Add the function to Nibe, then the two functions to Gale with their tests and documentation.
5. Compare sharp and plain gas, and update the book.

## Risks

- **The CPU test is 2D.** In 3D, eddies break up sooner, and mist in a low grid is open at the top. The trail
  may be weaker or less regular.
- **Curls may be too regular.** Real wakes at this size are turbulent. A little wind variation
  may be needed to break up the pattern.
- **Smoke may change character.** Less blur means more energy at small scales, so the smoke demo's
  settings need another look.
- **16-bit storage wasn't tested.** The correction is a small difference between similar numbers.

## Not included

- Advection-reflection, which also saves energy lost in the pressure step. It needs a second
  pressure solve, the most expensive part of the step.
- A finer grid. Halving the cells takes 8 times the memory, and still blurs.
- Particles or vortex filaments that carry detail through the grid.

## Further reading

Neither of these was read again for this design:

- [GPU Gems 3, chapter 30](https://developer.nvidia.com/gpugems/gpugems3/part-v-physics-simulation/chapter-30-real-time-simulation-and-rendering-3d-fluids)
  uses MacCormack advection for smoke on the GPU.
- Selle, Fedkiw, Kim, Liu and Rossignac, "An Unconditionally Stable MacCormack Method", 2008,
  introduces the limits used here.

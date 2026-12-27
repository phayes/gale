# Design: ground mist that swirls behind moving objects

Status: built. It builds on the
[smoke solver](smoke_solver.md) and covers the mist in
[issue 1](https://github.com/phayes/gale/issues/1). [What building it changed](#what-building-it-changed)
lists where the result differs from the first design.

## Summary

- **Mist reuses `solvers::gas` on a wide, low grid** of 128 × 16 × 128 cells of 1/8 m. Its functions
  and passes stay the same.
- **The grid is a window that follows the player.** It moves by whole cells. The `move` pass
  reads the old textures at an offset, so nothing needs an extra copy.
- **A formula describes undisturbed mist everywhere.** The grid only simulates what objects do to
  it. Mist outside the window comes straight from the formula.
- **Mist is pushed by its difference from normal, not by its weight.** Otherwise an untouched
  layer pours out through the sides of the grid.
- **Gale adds one small module, `effects::mist`,** with two functions on plain values. Nibe gains a
  function for light scattered by small droplets.
- **The first version needs gentle ground,** within about half a metre of level across the window.

The main trade-off is reach. Objects stir the mist only within about 8 m of the centre of the
window. Further away the mist drifts with the wind, but nothing disturbs it.

## What building it changed

- **The push uses the patchy density as normal,** not an even layer. Undisturbed patches then stay
  still too, and always match the mist drawn outside the grid. It also leaves one density function
  instead of two.
- **Faces that were outside air start with the wind after the grid moves.** Without this rule, a grid
  moving with the wind traced its leading face with the speed of the outside air. In a test with
  air crossing one cell per step, the same air sped up by 1 m/s on every step.
- **Swirl needs a lower limit.** Slow air is barely blurred, so from about 1 per second upwards
  `gas_swirl` turned rounding errors into ripples that filled the whole layer. The demo
  pushes only air that turns faster than once per second, with a swirl of 2. Beyond about 6,
  even the wake breaks up into noise the size of a cell.
- **Wakes were smooth tracks, not rows of curls.** Moving the air blurs it about as much as thick syrup
  would, which stops a slow object from shedding eddies. The demo now
  [undoes most of that blur](sharper_curls.md), and its wakes break into wisps. With that, use a swirl of
  only 0.5. At 1 or more, the wake turns into noise.
- **Sunlight passes through the simulated mist.** With an even layer's shade, the track hardly
  showed. A pass at half the grid's resolution now follows rays towards the sun, once per frame.
- **The weight is 0.3,** which keeps the track open for longer than 0.5.
- **The smoke and mist demos share four passes** in `gas_passes.wesl`.

## Why a 3D grid

| | Low 3D grid | Flat 2D grid |
|---|---|---|
| Mist parts around an object and closes behind it | Yes | Yes |
| Mist curls over, or is thrown up by a passing object | Yes | No |
| Mist flows over a low obstacle | Yes | No |
| New solver code | None | A second solver |
| Cells for a 16 m square | 262,144 | 16,384 |

Games often use a flat grid and stretch the result upwards. The
[GroundFog](https://github.com/Iwillbewarlock/GroundFog) mod for Skyrim covers about 176 m this
way, with cells of about 0.46 m. That suits distant fog. Here the swirl behind an object is the
whole point, and it's mostly vertical. A flat grid could later add wakes beyond the window.

## Grid

| | Value |
|---|---|
| Cells | 128 × 16 × 128, each 1/8 m wide |
| Size | 16 × 2 × 16 m |
| Usable height above the ground | About 1.5 m, after the outside layers |
| Step | 1/60 s |
| Memory | About 20 MB, including 4 MB for sharpening |

The outside layers match the smoke solver, and so do the textures and passes, except for two more of each
to sharpen the air and the mist. Mist uses one channel of `gas`.
Heat stays at zero.

Mist about 0.6 m deep leaves room for an object to throw it up. The formula is close to zero at
the top of the grid.

## Undisturbed mist

One function gives the normal density at a point, from its height above the ground:

`density * exp(-(height / depth)^2) * patches`

`patches` is slow noise that drifts with the wind and varies the mist from place to place. Its
smallest features span at least four cells, because the grid blurs anything finer. The drawing
adds fine curls everywhere, as the smoke demo does.

The formula is used in four places:

1. To fill the grid at the start, and cells that enter the window.
2. In the outside layers, so the wind carries mist in, not clear air.
3. As the density that disturbed mist slowly returns to.
4. For drawing mist outside the window. The two meet at the edge with the same density, and
   blend over the last few cells.

## Keep a still layer still

The outside layers have zero pressure. Real mist rests on the ground because the air beside it
carries the same weight. If the solver applies the whole weight, nothing holds the layer at the
sides.

Apply `gas_lift(density - normal, 0, material)` instead, where `normal` is the formula above.
Undisturbed mist then feels no force, denser mist sinks, and a cleared gap fills from
the sides.

A CPU test left an even layer alone for three seconds:

| Push | Fastest air | Mist left near the edge |
|---|---|---|
| The whole weight | 0.72 m/s | 60% |
| **The difference from normal** | **0 m/s** | **100%** |

Because of this, mist doesn't drain downhill by itself. It keeps its depth above the ground.

## Refill a cleared track

Two things close the gap behind an object. Heavier mist beside it flows in, and the density returns to
normal at a set rate. A ball of 0.3 m radius crossing at 2 m/s left this share of the mist
missing along its track:

| Weight, m/s² | Refill, 1/s | After 1 s | After 3 s | After 6 s |
|---|---|---|---|---|
| 0 | 0 | 36% | 29% | 33% |
| 0.5 | 0 | 36% | 22% | 15% |
| 1 | 0 | 36% | 18% | 11% |
| **0.5** | **0.1** | **35%** | **19%** | **10%** |
| 0.5 | 0.3 | 33% | 15% | 5% |

The demo uses a refill rate of 0.1 and a slightly lower weight of 0.3. The track stays visible for
several seconds. Without weight, it never closes.

## Move the window

Keep the window's lowest cell as whole numbers, and centre it on the player. Centring it ahead of
the camera would reach further, but turning around would throw away the wakes behind.

In `move`, each cell finds its place in the old window:

`old_cell = cell + window_now - window_before`

- If `old_cell` lies inside the old textures, call `gas_move_velocity` and `gas_departure` with it
  and write the result to `cell`.
- If not, the cell is new. Write the wind and normal density.
- Keep a face's velocity only if it touches the inside of the grid both before and after the move.
  Write the wind to the others.

The solver already reads one texture and writes another here, so this adds no pass or copy.
`moving_grid_contains_3d` in Nibe checks the first condition. Its slots, used for snow and
grass, don't fit: a sampler that blends across the wrap would mix opposite edges of the window.

Move the window only on frames that run a step. After a jump longer than the window, every cell
is new, which is what should happen.

**Leave the pressure where it is.** It is only the starting guess for the next solve. The CPU test
moved the window with a ball into a 1 m/s wind and compared 4 sweeps with 16:

| Pressure when the window moves | Velocity error at 1.5 m/s | At 5 m/s | Worst cell at 5 m/s |
|---|---|---|---|
| **Stays in place** | **0.5%** | **0.4%** | **1.6%** |
| Moves with the mist | 0.4% | 2.0% | 3.8% |
| Set to zero | 2.1% | 14.5% | 9.0% |

"Worst cell" is the largest net outflow left, as a share of the cell's volume per step.

In another test, a window that moved 23 times in two seconds matched one large fixed grid. The
density differed by at most 0.005, where normal mist is 1.

## Pressure sweeps

A low grid needs fewer sweeps than the smoke box, because every cell is near the open top.
A ball crossed at 1.5 m/s for a second, compared with 70 sweeps:

| Sweeps | Relaxation | Velocity error | Worst cell |
|---|---|---|---|
| 2 | 1.7 | Blows up | 455% |
| 3 | 1.5 | 0.3% | 0.2% |
| **4** | **1.5** | **0.2%** | **0.1%** |
| 8 | 1.7 | 0.1% | under 0.05% |

The demo uses 4 sweeps at 1.5. With swirl, a figure moving at up to 3 m/s and wind of 0.3 m/s, its worst
cell stayed at or below 0.4%. In wind of 3 m/s it reached 3%, and the flow stayed stable.

## Cost

A step takes **0.38 ms** on an Apple M1 Max with 4 sweeps, and the light takes 0.06 ms per frame.
[Sharpening the air and the mist](sharper_curls.md), which the demo now does, brings the step to
0.52 ms. The demo's own display showed 2.6 to 5.9 ms for drawing. Treat that as rough.

The demo draws at half resolution, and only marches through the low slab that holds mist.

## Objects

Objects are signed distance fields, as in the smoke solver, with their own velocity.

- An object thinner than about two cells, 0.25 m here, leaks. Use one capsule for a walking person,
  not two legs.
- Each face checks every object, so keep the list to about eight, nearest first.

## Ground

The ground is an obstacle, and heights in the formula are measured from it. The window follows the
ground's height under the player, in whole cells.

Ground that rises or falls more than about half a metre within the window leaves too little room
for the mist, or cuts it off at the bottom. The first version documents this limit. A taller
grid lifts it at a proportional cost.

## Functions

### Nibe

- `henyey_greenstein(cos_theta: f32, anisotropy: f32) -> f32`: how much light a cloud of small
  droplets scatters at each angle. It makes mist glow towards the sun. The smoke demo uses it
  too, in place of an ad hoc curve.

### Gale: `shaders/effects/mist.wesl`

```wesl
public struct MistLayer {
    density: f32,      // Density at the ground
    depth: f32,        // Height at which 37% of it is left
    patchiness: f32,   // 0 for an even layer, 1 for clear gaps between patches
    patch_size: f32,   // Width of a patch, in length units
    refill: f32,       // Rate at which disturbed mist returns to normal, 1/s
}

// Normal density at a horizontal `position`. `drift` is how far the wind has carried the patches.
// Subtract this before calling `gas_lift`.
mist_density(position: vec2f, height: f32, drift: vec2f, layer: MistLayer) -> f32

// Move the density towards normal over `dt` seconds.
mist_refill(density: f32, normal: f32, layer: MistLayer, dt: f32) -> f32
```

The module's introduction shows the moving window, and the difference from normal.
[Follow the player](../src/grids.md#follow-the-player) links to it.

## Tests

| Check | Independent expectation |
|---|---|
| Profile | Literal values at the ground, at `depth` and high above it |
| Patches | Average close to `density`, and move with the wind |
| Refill | Two half steps match one full step, and normal mist stays the same |
| Negative density difference in `gas_lift` | Pushes up by a literal amount |
| Still layer on a small grid | No air moves. Fails if the whole weight is applied |
| Moving window on a small grid | A blob stays at the same place in the world. Fails if the offset is missing or has the wrong sign |
| Window that moves with wind against it | No runaway air at any side |

The last three are in `mist_scene.test.wesl` and call the demo's own functions. They don't solve for
pressure, and leave out swirl and the figure. The sun's light and the drawing have no tests.

## Demo

Mist over gentle ground, early in the morning. A capsule wanders through it, or the user drags it.
The camera follows, which also moves the window. Sliders set the wind, depth, thickness, refill and fine
curls. A switch outlines the window, to check that its edge doesn't show. Changing the depth
fills the window again, because the mist outside changes at once.

## Risks

- **The edge of the window may show.** Densities match there, but disturbed mist that reaches the
  edge fades out. Blending hides it only if wakes have mostly closed by then. It didn't show in the
  demo.
- **Speed was only measured on one GPU.**
- **The CPU tests are simpler than the real thing.** They left out swirl and patches, and used
  smaller grids, one ball and flat ground.

## Not included

- Wakes outside the window, for example behind a distant car.
- Mist that drains down slopes or collects in hollows.
- Steep or broken ground.
- Mist forming or clearing with temperature.

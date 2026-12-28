# Design: a 3D solver for billowing smoke

Status: the Nibe functions, `solvers::gas` and the [demo](https://phayes.github.io/gale/demo/smoke.html)
are written, and [measured](#measurements). It covers smoke from
[issue 1](https://github.com/phayes/gale/issues/1), and leaves room for ground mist and for
the large fires in [issue 2](https://github.com/phayes/gale/issues/2).

The pressure part is out of date. [`solvers::gas_pressure`](../src/reference/solvers/gas_pressure.md)
now does it in blocks of cells, with a coarse grid for fire. Two block passes replaced the eight
sweeps and took a step from 0.92 to 0.43 ms. The [performance log](performance_log.md#pressure-in-blocks)
has the measurements.

## Summary

- **State lives in 3D textures.** Air and smoke use `rgba16float`, which samplers can blend.
  Pressure uses `r32float`, which a shader can update in place. Both work in core WebGPU.
- **Gale adds one module, `solvers::gas`.** It holds the physics of one cell. The application
  still owns the textures, passes and frame loop.
- **One Gale rule changes.** Two functions take texture and sampler parameters, because moving
  the air takes about ten texture reads per cell. All other functions take plain values.
- **Nibe gets the general math:** differences between cell faces, and one pressure relaxation step.
- **Pressure uses red-black relaxation,** eight sweeps per step, starting from the last step's
  pressure. No multigrid for now.
- **Objects can cover part of a cell face,** so a slowly moving object pushes air smoothly
  instead of jumping from cell to cell.

The main trade-off is a simple solver with a fixed box of cells. It suits one plume or a patch
of mist, not a whole landscape.

## Grid

Start with 64 × 96 × 64 cells of 1/16 m, a box of 4 × 6 × 4 m. Cells are cubes. The y axis
points up.

Smoke, heat and pressure belong to cell centres. Each velocity component belongs to the
centre of a cell face. Texel `(i, j, k)` holds the x velocity on that cell's low x face, the
y velocity on its low y face and the z velocity on its low z face. This avoids the
checkerboard errors that appear when velocity and pressure share the same points.

One layer of cells on each low side and two on each high side stand for the air outside. They
have zero pressure, the velocity of the surrounding wind and no smoke. Air can leave or enter
through them. Faces they share with inner cells move like any other face. The ground is an
ordinary obstacle.

The high sides need two layers because each cell stores its low faces, so the first outer layer
there holds the shared faces. With nothing beyond them, air blowing in reads back its own old
velocity and speeds up without limit. The first version had one layer, and strong swirl drove
its air past 300 m/s. With two layers it stays near 5 m/s.

### Textures

| Texture | Format | Contents | Copies |
|---|---|---|---|
| `velocity` | `rgba16float` | Velocity on the three low faces, m/s | 2 |
| `gas` | `rgba16float` | Smoke density, heating in kelvin, two spare channels for fire | 2 |
| `spin` | `rgba16float` | Curl of the velocity, and its length | 1 |
| `walls` | `rgba16float` | Open share of the three low faces, and of the cell | 1 |
| `divergence` | `r32float` | Net outflow of each cell, 1/s | 1 |
| `pressure` | `r32float` | Kept from step to step | 1 |
| `light` | `rgba16float` | Light reaching the smoke, at half resolution | 1 |

This takes about 22 MB. No pass writes more than three textures. The default WebGPU limit is four.

Why these formats:

- Core WebGPU can't write `r16float` or `rg16float` from a shader, so smaller formats would
  need an optional feature.
- Core WebGPU can't blend `r32float` texels with a sampler. Pressure and divergence never need it.
- In core WebGPU, only `r32float`, `r32uint` and `r32sint` can be read and written through one binding.
  Red-black relaxation needs that. Without it, each half sweep would need a second texture.

Limits to state in the module's documentation:

- Samplers round their blend weights, often to 1/256. Air that moves less than that share of a
  cell per step may not carry anything. At 60 steps a second that is about 0.015 m/s here.
- `rgba16float` keeps about three significant digits, which leaves a little divergence behind.

## One step

Use a fixed step of 1/60 s. Keep it fixed because the starting pressure comes from the last step.

| Pass | Reads | Writes | Work |
|---|---|---|---|
| 1. `move` | velocity A, gas A | velocity B, gas B | Carry velocity, smoke and heat with the air |
| 2. `spin` | velocity B | spin | Measure how the air turns |
| 3. `push` | velocity B, gas B, spin | velocity A, gas A, walls | Add smoke, lift, swirl and obstacles |
| 4. `measure` | velocity A | divergence | Find where air piles up |
| 5. `relax`, 16 dispatches | pressure, divergence, walls | pressure | Update red cells, then black cells, 8 times |
| 6. `release` | velocity A, pressure, walls | velocity B | Remove the pile-up |
| 7. `light` | gas A | light | Shade the smoke |

Gas ends each step where it began. Velocity ends in the other copy, so the application keeps
two sets of bind groups and alternates them.

### Move

Trace each point back along the air for one step and read the old value there. This stays
stable at any speed. It also blurs detail, which the swirl force and noise in the drawing hide.

Each velocity component sits on a different face, so its trace starts from a different point.
A cell needs nine blended reads for velocity and two for gas.

Use linear filtering. A sharper filter [looked worse](#measurements).

### Push

- **Lift:** `gravity * heating / (ambient + heating)` upwards. This stays below `gravity`
  however hot the gas gets. Subtract `weight * smoke`, so dense mist sinks.
- **Swirl:** push air around the places where it already turns, to restore eddies the grid
  blurs away. This adds energy on purpose, so strength defaults to a small value.
- **Fade:** smoke thins and heat drops exponentially, at rates that don't depend on `dt`.
- **Obstacles:** see below.

### Obstacles

Obstacles are signed distance fields, as elsewhere in Gale. For a face with its centre at
distance `d` from the surface, the open share is `clamp(0.5 + d / spacing, 0, 1)`.

Store `mix(solid_velocity, air_velocity, open)` on the face. The net outflow of a cell is then
the plain difference of its faces, and pressure changes a face only by its open share. A fully
covered face keeps the object's velocity.

What follows from this:

- Partly covered faces take on the object's velocity over several steps, so air sticks to
  surfaces a little. That helps an object stir the mist behind it.
- Smoke inside an object is removed.
- An object thinner than about two cells leaks. Document this.
- Air sealed in a closed space can't leave when squeezed, and its pressure keeps growing.
  Keep every open cell connected to the outer layer.

### Pressure

Solve `sum(open * (p_neighbour - p)) / spacing^2 = divergence` over the six faces. Here `p` is
pressure already multiplied by `dt / density`. Then subtract `open * (p - p_low) / spacing` from
each face.

Checkerboard order lets a dispatch update every red cell while reading only black ones, and the
other way round. Over-relaxation moves each cell 1.7 times as far as the plain update.

A CPU test compared cheap settings with a near-exact solve on this grid. A hot blob rose through
it while a ball crossed at 1.5 m/s, for 40 steps. The test left out `move`.

| Sweeps | Over-relaxation | Starts from last pressure | Velocity error | Divergence left |
|---|---|---|---|---|
| 8 | 1 | Yes | 3.6% | 22% |
| **8** | **1.7** | **Yes** | **0.4%** | **10.5%** |
| 16 | 1.7 | Yes | 0.2% | 3.3% |
| 8 | 1.85 | Yes | 0.8% | 55% |
| 8 | 1.7 | No | 2.2% | 58% |
| 20 | 1 | No | 5.3% | 38% |

Starting from the last pressure matters most. The [demo's measurements](#measurements) agree.

## Functions

### Nibe

General math, to be added through Nibe's own workflow:

- `face_divergence_3d(low: vec3f, high: vec3f, spacing: vec3f) -> f32`
- `face_gradient_3d(centre: f32, low: vec3f, spacing: vec3f) -> vec3f`
- `relax_poisson_3d(centre, low, high, low_weight, high_weight, source, spacing, relaxation) -> f32`,
  which returns `centre` unchanged when every weight is zero

The existing `central_divergence_3d` can't replace the first one. It measures across two cells and
misses checkerboard patterns.

### Gale: `shaders/solvers/gas.wesl`

```wesl
public struct GasMaterial {
    ambient: f32,   // Temperature of the surrounding air, kelvin
    gravity: f32,   // Length units per second squared
    weight: f32,    // Downward acceleration per unit of smoke
    swirl: f32,     // Strength of the restored eddies
    fade: f32,      // Rate at which smoke thins, 1/s
    clearing: f32,  // Density lost per second, so thin smoke reaches zero
    cooling: f32,   // Rate at which heat drops, 1/s
}

// These take textures, because they need many blended reads.
gas_move_velocity(velocity: texture_3d<f32>, smooth_sampler: sampler, cell: vec3u, spacing: f32, dt: f32) -> vec3f
gas_departure(velocity: texture_3d<f32>, smooth_sampler: sampler, cell: vec3u, spacing: f32, dt: f32) -> vec3f
gas_velocity(velocity: texture_3d<f32>, smooth_sampler: sampler, point: vec3f) -> vec3f

// These take plain values.
gas_lift(smoke: f32, heating: f32, material: GasMaterial) -> f32
gas_swirl(spin: vec3f, spin_growth: vec3f, spacing: f32, material: GasMaterial) -> vec3f
gas_fade(gas: vec2f, material: GasMaterial, dt: f32) -> vec2f
gas_open(distance: f32, spacing: f32) -> f32
gas_wall(air: vec3f, solid: vec3f, open: vec3f) -> vec3f
gas_release(velocity: vec3f, pressure_gradient: vec3f, open: vec3f) -> vec3f
```

`gas_departure` returns the texture coordinate to read smoke and heat from, so callers can choose
the filter and carry extra channels. `gas_velocity` reads the air at any point. The spin pass needs
it at cell centres, and embers can drift with it.

The contributor guide allows texture and sampler parameters where a function needs filtered reads.
Modules still never declare them.

## Tests

niffer can now run tests with 3D textures, so the real formats and samplers are covered.

| Check | Independent expectation |
|---|---|
| Uniform wind stays uniform | The same velocity in every cell, away from the edges |
| A smooth blob in uniform wind | Its centre moves by `velocity * dt` |
| Each velocity component traces from its own face | A linear shear flow, worked out by hand |
| Relaxation on a small closed-form problem | A sine wave with a known discrete solution |
| Release removes divergence | Remaining divergence below a stated bound, and well below the start |
| A covered face | Keeps the object's velocity exactly |
| Lift | Zero without heat, below `gravity` at 5000 K, and negative for cold mist |
| Fade | Two half steps match one full step |
| Swirl | Zero for uniform wind, and turns a single vortex in its own direction |
| Air blown in through each high side | Stays below the speed the push can add while the air crosses the box |

The demo also reports the largest remaining divergence. The benchmark page times each pass.

## Measurements

Measured on 2026-12-26 in Chrome on an Apple M1 Max, with the demo's default settings. These are
medians from the benchmark page.

| Pass | Time |
|---|---|
| `move` | 0.08 ms |
| `spin` | 0.04 ms |
| `push` | 0.10 ms |
| `measure` | 0.01 ms |
| `relax`, 16 dispatches | 0.66 ms |
| `release` | 0.02 ms |
| **Whole step** | **0.92 ms** |
| `light`, once per frame | 0.12 ms |

A whole step takes 0.43 ms with 48 × 72 × 48 cells and 3.2 ms with 96 × 144 × 96.

The next table compares sweep counts over the first four seconds. The worst cell is the largest
remaining net outflow, as a share of the cell's volume per step. Smoke height is the average
height of the smoke above the bottom of the grid after four seconds.

| Sweeps | Worst cell | Smoke height |
|---|---|---|
| 2 | over 500% | 0.57 m |
| 4 | 1.6% | 1.78 m |
| 6 | 0.7% | 1.78 m |
| **8** | **0.3%** | **1.78 m** |
| 16 | 0.1% | 1.78 m |
| 64 | 0.1% | 1.78 m |

What follows:

- **Keep eight sweeps.** Four already carry the smoke just as high, but two make the flow blow
  up, so eight leaves a margin. Multigrid isn't needed.
- **Keep 64 × 96 × 64 cells.**
- **Keep the linear filter.** Reading `gas` with `sample_catmull_rom_3d` kept edges sharper, but
  combed the smoke into vertical streaks and took `move` from 0.08 to 0.18 ms. Curl noise in the
  drawing adds the fine detail instead.

## Next

[Ground mist](ground_mist.md) in a low grid that follows the player is built. Fuel and
expansion for fire aren't designed yet.

## Risks

- **Speed is only known on one GPU.** The RTX 3050 is limited to light use for now.
- **The demo's own passes aren't tested.** `gas_grid.test.wesl` runs moving, pushing and pressure
  on a small grid with the demo's edge rules, and fails if air entering a high side runs away. It
  leaves out smoke, heat, swirl and solid objects, and repeats the passes instead of running
  `smoke_step.wesl`, because niffer can't bind uniforms or run a shader's own entry points.
- **Wind changes arrive slowly.** Wind enters only through the outer layer, so a gust takes time to
  cross the box.

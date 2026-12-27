# Design: fireballs and large fires

Status: in progress. It extends the
[3D grid solver](https://github.com/phayes/gale/blob/master/docs/design/smoke_solver.md),
`solvers::gas`, and covers the second half of [issue 2](https://github.com/phayes/gale/issues/2). The
campfire half is done, with procedural flames.

## Summary

- **One new function burns fuel.** `effects::fire::fire_step` updates the gas in one cell and
  returns how fast it swells. The solver itself doesn't change.
- **No new textures.** Fuel and used air fill the two spare channels of the gas texture. The
  swelling goes in the spare channel of the texture for walls.
- **Fuel needs oxygen.** A cloud of rich fuel uses up its own oxygen in a flash. After that, it
  burns only where it mixes with air, so a fireball keeps burning as it rolls upwards.
- **Expansion follows from temperature.** Hot gas fills more room, by the ideal gas law, so there is no
  setting for it.
- **Soot gives the light.** The smoke that blocks light is also what glows, so cold
  smoke is dark and hot smoke is bright, without a separate flame texture.
- **A demo page** shows a fireball on demand and a fire that keeps burning, at dusk.

The main cost is pressure. A fireball swells suddenly, and the solver needs about three times as many
pressure steps as for smoke.

## State

| Channel | Value | Unit |
|---|---|---|
| x | Smoke density | As for smoke |
| y | Heating above the surrounding air | K |
| z | Fuel | 1 uses up the oxygen of fresh air of the same mass |
| w | Used air | Share of the oxygen that is missing |

Fresh air is zero in all four, so the outside layers stay as they are. Fuel and used air are shares of the
mass of the gas, and the expansion of the gas leaves them unchanged. Smoke density is an amount per
volume, so it thins as the gas swells.

## One step in a cell

1. **Burn.** Above the ignition temperature, `min(fuel, 1 - used air)` shrinks by `exp(-burn_rate × dt)`.
   The burnt share adds heat, soot and used air.
2. **Cool.** Hot soot loses heat with the fourth power of its temperature. `ember_cool` already does this
   without overshooting.
3. **Expand.** The volume of the gas grows with its temperature, so the gas must flow out at
   `ln(T_after / T_before) / dt`. Cooling gas shrinks by the same rule.
4. **Thin the smoke** by the same ratio of temperatures.

## Order of passes

The passes are those of the smoke demo. Only two change:

- `push_gas` adds fuel and heat at the source, calls `fire_step`, and stores the expansion in `walls.w`.
- `measure_outflow` subtracts `walls.w` from the net outflow. The pressure then settles where the
  net outflow equals the expansion. Smoke and mist store zero there and behave as before.

## Pressure

These are measurements from the demo's fireball, on 64 × 96 × 64 cells at 60 steps per second. Each step starts from
the pressure of the last one, with a relaxation of 1.7. "Error" is how much too much or too little gas leaves the worst
cell, as a share of its volume per step.

| Even-odd pairs | First step | Largest after that | Typical |
|---|---|---|---|
| 8 | 19% | 7.5% | 1.4% |
| 16 | 8.6% | 2.7% | 0.5% |
| 24 | 6.2% | 2.0% | 0.3% |
| 32 | 4.7% | 1.7% | 0.2% |
| 64 | 2.2% | 1.0% | 0.1% |

The demo uses 24. A step then takes 2.5 ms on an Apple M1 Max, and 2.1 ms of that is pressure. A
multigrid solver would settle faster. It is general mathematics, so it would belong in Nibe, and is
only worth writing if this isn't fast enough.

## Light

Each sample along a view ray blocks some light and adds `blackbody_colour × blackbody_brightness` for its
temperature, times the share it blocks. This is how soot glows.

The fire also lights the ground and its own smoke. One pass sums the glow in blocks of cells, and
each block then acts as a small lamp.

## Limits

- **No blast.** The air can't be squeezed, so there is no shock wave and nothing is thrown outward faster
  than the gas swells.
- **Hot gas is as heavy as cold air.** Real gas at 2000 K is seven times lighter, so it speeds up
  faster. `gas_lift` allows for the lift but not for the smaller mass. The demo makes up for
  some of this with gravity of 16 m/s². The exact fix is to divide the weight of each face by the density
  of its gas, in both the pressure steps and `gas_release`.
- **The box doesn't follow the fireball.** It has to be large enough. In tests with 279 to 1708 kg of
  propane, fireballs grew to about `5.8 M^(1/3)` metres across for `M` kilograms and burned for about
  `0.45 M^(1/3)` seconds. The same formula gives 6 m for 1 kg, which fits the demo's box of 11.5 m.
- **Nearly spent gas can keep burning.** Half-floats can't hold a change in used air below about 0.0005. The last
  percent of the oxygen may then never run out. The heat this adds is small next to what the gas
  loses by glowing.

## Prior art

- [Feldman, O'Brien and Arikan, 2003](https://doi.org/10.1145/882262.882336): explosions with an
  incompressible solver, where burning adds outflow to the pressure equation. The basis for this design.
- [Flameworks, GTC 2014](https://www.slideshare.net/slideshow/flameworks-gtc-2014/33407873): fuel,
  ignition temperature, expansion and cooling with the fourth power of temperature, in real time. It solves
  the pressure with multigrid.
- [NVIDIA Flow](https://docs.omniverse.nvidia.com/extensions/latest/ext_fluid-dynamics/understanding.html):
  stores temperature, fuel, burn and smoke, with separate settings for expansion and lift per
  burnt fuel. This design ties both to temperature instead.
- [Fire Dynamics Simulator](https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.1018e6.pdf): slow
  flow with strong heating, and burning limited by how fast fuel mixes with air. The source for the oxygen limit.
- [Nguyen, Fedkiw and Jensen, 2002](https://www-graphics.stanford.edu/~henrik/papers/fire/): light from
  glowing soot.
- [HSE report RR1185](https://www.hse.gov.uk/Research/assets/docs/rr1185.pdf): the size and duration
  of propane fireballs.

Patents US 8,289,327 and US 8,760,449 cover refining a coarse fire in 2D slices. This design doesn't
do that.

## Not included

Fire that spreads between objects, damage to objects, blast waves and sound.

# Performance log

Working notes for [issue 10](https://github.com/phayes/gale/issues/10): what was tried, what
it saved and what is left to try. Times are GPU microseconds on an Apple M1 Max unless
noted.

## State of the work

| Chunk | State |
|---|---|
| Pressure in blocks, with a coarse grid | Done |
| Same look, less work: sails, rigging, soft objects, grass | Done |
| Shared collision grid | Done |
| Rest: ropes, cloth, water, soft ground, soft objects, leaves | Done |
| Drawing: flames, soft shadows, gas | Done |
| Rest: every effect has a way to rest or a reason why not | Done |
| Settings with their cost and error | Done, in [Quality and speed](../src/quality_and_speed.md) |
| Other layouts: hair, short ropes, packed grids, larger workgroups | Done |
| Benchmark page: hair | Done. Soft objects, sails and rigging only through `?profile` |
| Remaining ideas | In progress |

## Rules

- Measure before and after on the benchmark page. Keep only what pays.
- Do one untimed run first, then alternate the versions being compared.
- Commit each reviewed chunk to the local `performance` branch.
- **Trust totals, not single rows, of `?profile`.** Passes overlap on the GPU, and the profile
  gives the time to whichever pass ends first. A row can include up to 1 ms of its neighbour. An
  empty compute pass shows about 0.65 ms.

## Prior art

- **Indirect dispatches are dear in browsers.** The WebGPU solver
  [three-avbd](https://github.com/sbobyn/three-avbd/pull/146) measured about 8 µs for an
  indirect dispatch against 0.7 µs for a direct one on an M4 Max. Most of it is Chrome
  checking the arguments. Sleeping must therefore share one indirect dispatch among many
  objects. The same holds here: about 7 to 8 µs.
- **Skipping the whole step saves the most.** In the same project, a pile that was fully
  asleep still cost 0.55 ms while its passes were recorded, and almost nothing once the CPU
  [skipped them](https://github.com/sbobyn/three-avbd/pull/176).
- **Work only around the smoke.** [Operandi](https://github.com/operandi3d/operandi/pull/976)
  steps a box around the busy cells plus a margin. A small fire in a large domain became many
  times faster on the CPU. Its multigrid solver needs about 5 iterations instead of 40.
- **Coarse grids that fit in shared memory** can be solved with many sweeps in one dispatch, as
  a [tall-cell multigrid patent](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/9087411)
  describes. That matters because dispatches are a fixed cost.
- **Skipping empty bricks in volumes** needs bricks padded by the filter's reach, and rays that
  return to the [same sample positions](https://github.com/lazarusA/octant/pull/98) after a
  jump. Otherwise the picture changes.
- **Grass** in Ghost of Tsushima stores contact in a shared displacement buffer instead of
  testing objects per blade, according to second-hand descriptions of its GDC talk.

## Ideas

Marks: **[ ]** to test, **[x]** kept, **[-]** tested and dropped.

### From issue 10

- [x] Pressure in 8 × 8 × 8 blocks in workgroup memory, shifted between passes.
- [x] Multigrid or a coarse first solve for pressure.
- [x] Shared collision grid for the shape list.
- [-] Update grass less often by distance. With the shared collision grid, choosing the patches
  cost more (83 µs) than it saved (74 µs before).
- [-] Shear and bending every other step in cloth. It is unstable. See the results.
- [-] Long ocean waves less often. Not built: it could save at most about 0.1 ms and would need
  interpolation to hide the jumps.
- [x] 16-bit numbers. Water cells take 8 bytes instead of 12, soft ground 12 instead of 20.
- [x] Sails: work out areas once. Rest lengths are still found in every pass.
- [x] Grass contact: test the root's distance first. It helped in the meadow. In the tumble demo it
  was slower than the collision grid.
- [x] Soft objects: keep the rest shape's sums.
- [x] Find out why a pressure pass is slow. See the results.
- [x] Volume drawing: measure and skip empty space.
- [-] Volume drawing: fewer samples far away. Dropped: it only speeds up drawing.
- [x] Ropes: one lane per short rope. Better up to about 16 points. See `effects/rope.wesl`.
- [x] Hair: keep the strand in local variables. 16,384 strands went from 385 to 210 µs.
- [-] Water and snow: several steps in one dispatch. Soft ground of 1024 × 1024 cells went from
  373 to 983 µs, since every group also has to work out a border around its cells.
- [-] Rigging: regroup the ropes. Waiting between passes costs nothing next to a rope solve, which
  takes 6 to 7 µs. A cheaper solve and fewer steps gave more.
- [-] Rigging: solve all ropes at once instead of in 25 passes. At equal cost it is no better than
  the passes. See the results.

### New

- [x] Fewer pressure sweeps when the flow is calm, with the old pressure as a start. A steady fire
  now runs one pair of passes. (Codex)
- [x] Rigging: solve ropes without pulleys directly. 101 of the ship's 109 ropes have none. The
  rigging went from 950 to 660 µs.
- [-] Cloth: 256 lanes per sheet. A plain sheet went from 297 to 224 µs, but the flags from 311
  to 348 and the sails from 1160 to 1372.
- [x] Map of the gas: sample each place once per workgroup and share the result as bits. The map is
  the same. With a margin of 4 cells it takes 16 instead of 164 µs. (From an idea by Codex)
- [ ] Skip moving the gas in empty tiles. (Codex)
- [ ] Rigging: work out how a body responds to a push once per rope instead of twice. (Codex)
- [-] Light half of the smoke's volume in each frame. Dropped: it only speeds up drawing, and Gale
  is a physics library.
- [x] Soft objects: the stretchy fit works out the rotation a second time. (Codex)
- [x] Swirl push evaluates the same cells up to four times. Store the result once. A smoke step
  went from 422 to 379 µs. (Codex)
- [ ] Fire and mist work out burning and settling twice per cell. (Codex)
- [x] Fire fuel noise: skip it outside the reach of the source. (Codex)
- [x] Sails: arrays for eight points per lane, but only two are used. (Codex)
- [ ] Ocean: five iterations to find the water under a point. Try two or three. (Codex)
- [-] Ocean demo: foam, barrels and boat parts cost time when hidden. Dropped: it only helps one
  demo. (Codex)
- [ ] Trees: rebuild the skeleton's fixed data once instead of every frame. (Codex)
- [ ] Cloth: a graph with fewer colours, or larger groups per lane.
- [ ] Smoke: step only the blocks around the smoke, as Operandi does. `cover_gas` already finds them.
- [x] Grass: keep the blades of a workgroup together, so whole patches can skip.
- [x] Fire: light the ground once per frame instead of adding up 96 lamps per pixel.
- [x] Soft shadows: list the parts that can block the light, then march only through those.
- [x] Flames: return early where bounds on the noise rule out any gas, and take double steps through
  empty space.
- [-] Cannon smoke: check once per cell for the hull and the jets. The frame took the same time.
- [ ] Check every demo shader with Tint in CI. Chrome rejects some shaders that naga accepts.

## Bugs found on the way

- [x] `ship_sails::move_sheet` added up contact forces over the steps but kept only the last rod's
  index, so one rod could receive the force of several. (Codex)
- [ ] `mist_draw::collect` may run out of samples about 36 m along a level ray, short of the
  120 m horizon. (Codex, to check)
- [x] Tint rejected the ship's sails between `4a001e9` and `8f7d33b`, so the ship demo failed in
  Chrome. A barrier stood in a branch that Tint can't prove uniform.

## Results

### Whole demos

`?profile` on any demo page times each pipeline and render pass over 240 frames of 1/60 s each.
At 1024 × 768 and two pixels per point, in ms per frame. "Before" is `master` at `cc19e79`:

| Demo | Before | Now | What changed most |
|---|---:|---:|---|
| Ship | 8.9 | 4.5 | sails 2.96 → 1.1, rigging 2.87 → 0.66 |
| Meadow | 7.6 | 5.0 | campfire 4.4 → 2.0 |
| Fire | 6.4 | 2.8 | pressure 2.16 → 0.4 in a steady fire, march 1.97 → 1.3, paint 1.77 → 0.45 |
| Soft objects | 4.5 | 2.3, or 1.6 at rest | drawing 3.5 → 1.6, step 0.99 → 0.63, or 0 at rest |
| Tumble | 3.3 | 3.0 | |
| Smoke | 2.7 | 2.0 | pressure 0.73 → 0.24 |
| Ocean | 2.6 | 2.5 | |

### Pressure in blocks

A 64 × 96 × 64 grid with a moving ball. The fire adds an explosion. "Left" is the root mean square
of the flow that a step leaves unbalanced, in cell volumes per second. "Worst" is the largest cell,
averaged over the steps.

| Method | Smoke µs | Left | Worst | Fire µs | Left | Worst |
|---|---:|---:|---:|---:|---:|---:|
| Before: 8 pairs for smoke, 24 for fire | 655 | 0.0042 | 0.135 | 1958 | 0.0174 | 0.151 |
| 1 pair of block passes | 156 | 0.0071 | 0.42 | | | |
| 2 pairs of block passes | 303 | 0.0025 | 0.116 | | | |
| 1 pair with a coarse grid | 270 | 0.0044 | 0.323 | 279 | 0.0283 | 1.101 |
| 2 pairs with a coarse grid | | | | 541 | 0.0070 | 0.240 |
| 3 pairs with a coarse grid | | | | 811 | 0.0047 | 0.088 |

- **Kept:** one pair for smoke and mist, and two pairs with a coarse grid for fire. A smoke step
  went from 926 to 418 µs and a fire step from 2277 to 852 µs. One pair stayed stable for 1500 steps
  with a ball moving through the smoke.
- **Why the old passes were slow:** half of the invocations had nothing to do in each pass, and every
  pass read the whole neighbourhood from textures again. In a block pass, each invocation owns one
  even and one odd cell, and four updates read shared memory only.
- **The coarse grid needs care at the edges.** Without a larger weight for the outermost faces, it
  overshot there and blew up.
- **Working out the fixed factors once** saved 20% of a block pass.
- **For Nibe:** a block solver for this equation is general and could move there.

### Shared collision grid

A pass writes the shapes near each grid cell as bits. Every effect then tests only those.

| Work, with 64 shapes | Before | After |
|---|---:|---:|
| Grass, 100,000 blades | 279 | 93 |
| Leaves | 133 | 44 |
| Pushing the smoke | 512 | 67 |
| A whole smoke step | 627 | 180 |

Filling the grid takes 23 µs with 64 shapes. It pays off from about five shapes.

### Rest

| Effect | Moving | At rest |
|---|---:|---:|
| 256 ropes of 32 points | 32 | 5 |
| 64 flags of 512 points | 311 | 6.5 |
| Water, 1024 × 1024 | 33 (56 before packing) | 23 |
| Sand, 256 × 256 | 30 (38) | 15 |
| Sand, 1024 × 1024 | 268 (375) | 56 |
| 100,000 leaves | 33 | 11.5 |
| Four soft objects | 634 | 0 |

- **A dispatch that depends on the one before costs about 3 µs** even if it does nothing. Water grids
  of 256 × 256 and smaller finish so quickly that checking tiles costs more than it saves.
- **Water tiles:** letting every lane check its neighbours was slower than the work itself. A list
  with indirect dispatches never got below 8.5 µs. A separate pass that checks each tile won.
- **The CPU can skip a whole effect.** Soft objects do that, from poses that the demo reads back.

### Grass in patches

Each workgroup's 64 blades now stand in one small patch.

| Blades | Before | After |
|---|---:|---:|
| 100,000, all updated | 40 | 25 |
| 100,000, only those nearby | 29 | 13 |
| 1,000,000, all updated | 295 | 179 |
| 1,000,000, only those nearby | 217 | 74 |
| 100,000 with 64 shapes | 93 | 54 |

### Steps per second

`?run=settings` on the benchmark page lets a rope and a sheet swing for three seconds. It compares
each with a very fine run. The tables with the worst stretch and the mean distance from that run are
in [Quality and speed](../src/quality_and_speed.md#steps-per-second).

- **Solving shear and bending every other step doesn't work.** Their links are stiff, so each solve
  closes the whole gap that built up over two steps. The velocity then counts it as built up in
  one, and the cloth gains energy. Even with the compliance halved to keep the average force, a
  sheet ended up 60 to 74 cm off at 10 and 20 steps per frame. Fewer full steps save as much and
  stay within 2.3 cm.
- **The ship's rigging** runs at 240 steps per second instead of 480. Between 15 and 20 m/s of wind,
  it breaks at the same wind and loses about the same number of spars at 480, 240 and 120 steps.
- **The ship's sails** run at 600 steps per second instead of 1200. They stretch 0.4% more than at
  2400 instead of 0.2% more. Points shake no more, even at 360 steps.

### All ropes at once

The ship's rigging solves its 109 ropes in 25 passes, then its joints in 5. In this test, all ropes
were solved from the same positions instead. Each spar's mass was split among its taut ropes, so that
their sum couldn't overshoot and both ends of a rope still felt the same force. The joints kept their
passes. "Shake" is the mean change in a spar's movement from frame to frame, over 5 seconds.

| Solve | Steps per second | µs per frame | Shake at 10 and 15 m/s | Spars lost at 10, 15 and 20 m/s |
|---|---:|---:|---|---|
| In passes | 120 | 424 | 0.11, 0.30 mm | 0, 0, 9 |
| In passes | 240 | 679 | 0.13, 0.23 mm | 0, 0, 11 |
| In passes | 480 | 1173 | 0.21, 0.29 mm | 0, 0, 12 |
| At once | 120 | 464 | 0.12, 0.47 mm | 0, 3, 9 |
| At once | 240 | 579 | 0.09, 0.16 mm | 0, 0, 9 |
| At once | 480 | 817 | 0.14, 0.22 mm | 0, 0, 9 |
| At once | 960 | 1267 | 0.26, 0.37 mm | 0, 0, 11 |

- **Dropped.** A step costs about 58 instead of 125 µs, but the ropes are softer. At 240 steps per
  second, one spar moved up to 0.5 m from where it stood with 480 ordered steps, against 0.14 m for the
  ordered solve. It takes 480 steps to match the ordered solve at 240, and that costs more.
- About 175 µs of each frame went into finding the ropes on each spar. Preparing those lists
  beforehand would bring 480 steps to an estimated 640 µs. That is still no real gain, and every
  application would have to prepare the lists.
- Light yards and heavy loads were not tested on their own, since the ship already ruled it out.

### Drawing

| Pass | Before | After | Change |
|---|---:|---:|---|
| Campfire, half resolution | 3500 | 1615 | Early exits, then double steps through empty space |
| Campfire, blending | 906 | 438 | The same |
| Soft objects | 3500 | 1640 | Shadow rays test only the parts that can block the lamp |
| Fire, march | 1950 | 1300 | Skip empty blocks |
| Fire, paint | 1770 | 450 | Light on the ground from a texture |
| Cannon smoke, march | 2470 | 990 | Skip empty blocks |
| Smoke, march | 890 | 770 | The same |

- **Early exits in `flame_sample`** changed the density at 60,000 random points by at most one part in
  a million.
- **The map of empty blocks** costs 64 µs for 64 × 96 × 64 cells and 190 µs for the ship's million. It
  pays when much of the view through the grid is empty. In the smoke demo it only breaks even.
- **For Nibe:** the map and `empty_ahead` work for any density texture. So does the test that tells
  whether a sphere can block a soft shadow.

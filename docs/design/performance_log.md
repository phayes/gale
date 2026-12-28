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
| Rest: ropes, cloth, water, soft ground, soft objects | Done |
| Drawing: flames, soft shadows, gas | Done, then mostly removed from the demos |
| Rest: every effect has a way to rest or a reason why not | Done |
| Settings with their cost and error | Done, in [Quality and speed](../src/quality_and_speed.md) |
| Other layouts: hair, short ropes, packed grids, larger workgroups | Done |
| Benchmark page: hair | Done. Soft objects, sails and rigging only through `?profile` |
| Pressure solver in the library | Done, in `solvers::gas_pressure` |
| Remaining ideas for library functions | Done |

## Rules

- **Optimizations belong in `shaders/`.** Examples and demos only get light tuning that shows good
  practice. Drop ideas that help a single demo.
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
- [-] Map of the gas: sample each place once per workgroup and share the result as bits. The map took
  16 instead of 164 µs. Removed with the map itself, which only sped up drawing. (From an idea by Codex)
- [-] Skip moving the gas in empty tiles. Dropped: it needs the map of the gas. (Codex)
- [-] Rigging: work out how a body responds to a push once per rope instead of twice. It saved less
  than 1%. (Codex)
- [x] Rigging: load and store each body once per joint instead of twice. It saves 2 to 3%. (Codex)
- [-] Light half of the smoke's volume in each frame. Dropped: it only speeds up drawing, and Gale
  is a physics library.
- [x] Soft objects: the stretchy fit works out the rotation a second time. (Codex)
- [-] Swirl push evaluates the same cells up to four times. Store the result once. A smoke step
  went from 422 to 379 µs. Removed, since it needs another pass and texture in every gas demo. (Codex)
- [-] Fire and mist work out burning and settling twice per cell. Dropped for the same reason. (Codex)
- [x] Fire fuel noise: skip it outside the reach of the source. (Codex)
- [x] Sails: arrays for eight points per lane, but at most four are used. (Codex)
- [-] Sails: share the rods near a sail between all invocations. Removed, although the sails took
  1070 µs with it and 1430 without. It added a lot of code to one demo. Without either that or a
  better loop order, they took 2040. Now each invocation works out a rod once for its own points.
- [-] Ocean: five iterations to find the water under a point. Try two or three. Dropped: `effects::ocean`
  leaves the number to the caller, and the demo spends little time on it. (Codex)
- [-] Ocean demo: foam, barrels and boat parts cost time when hidden. Dropped: it only helps one
  demo. (Codex)
- [x] Trees: work out the connections once instead of every frame. See the results. (Codex)
- [x] Trees: visit only the points that a branch carries, not all points of the tree. See the
  results. (Codex)
- [-] Cloth: a graph with fewer colours, or larger groups per lane. Dropped without a test: an inner
  point has 12 links, so 12 passes are already the fewest possible. Solving runs of links in one lane
  changes the order of the solve, and so also tearing and pin forces. (Codex)
- [-] Smoke: step only the blocks around the smoke, as Operandi does. Dropped: every gas demo would
  need a map of its blocks.
- [-] Sand: skip spreading where no loose sand is near. It saved 2% of a grid of 1024 × 1024 cells and
  cost 2% on 128 × 128. (Codex)
- [-] Soft objects: let one invocation work out the rotation and share it. Leaving the rotation out
  altogether saves only 40 of 634 µs, so sharing it can't pay. (Codex)
- [-] Fire and smoke: return early for cold, clean air. No difference. (Codex)
- [x] Grass: keep the blades of a workgroup together, so whole patches can skip.
- [x] Fire: light the ground once per frame instead of adding up 96 lamps per pixel.
- [-] Soft shadows: list the parts that can block the light, then march only through those. Removed:
  it only sped up drawing in one demo.
- [x] Flames: return early where bounds on the noise rule out any gas.
- [-] Flames: take double steps through empty space. Removed: it only sped up drawing in one demo.
- [-] Leaves: skip those that lie still. 100,000 leaves went from 33 to 11.5 µs. Removed: a demo needs
  a second check of the collision grid for it, and 4000 leaves cost next to nothing.
- [-] Cannon smoke: check once per cell for the hull and the jets. The frame took the same time.
- [ ] Check every demo shader with Tint in CI. Chrome rejects some shaders that naga accepts.

## Bugs found on the way

- [x] `ship_sails::move_sheet` added up contact forces over the steps but kept only the last rod's
  index, so one rod could receive the force of several. (Codex)
- [ ] `mist_draw::collect` runs out of samples about 36 m along a level ray, short of the 120 m
  horizon. Only very thin mist lets you see that far. It only affects drawing in one demo. (Codex)
- [x] Tint rejected the ship's sails between `4a001e9` and `8f7d33b`, so the ship demo failed in
  Chrome. A barrier stood in a branch that Tint can't prove uniform.

## Results

### Whole demos

`?profile` on any demo page times each pipeline and render pass over 240 frames of 1/60 s each.
At 1024 × 768 and two pixels per point, in ms per frame. "Before" is `master` at `cc19e79`:

| Demo | Before | Now | What changed most |
|---|---:|---:|---|
| Ship | 8.9 | 4.9 | sails 2.96 → 1.44, rigging 2.87 → 0.65 |
| Meadow | 7.6 | 6.5 to 7.4 | |
| Fire | 6.4 | 3.3 | pressure 2.16 → 0.4 in a steady fire, paint 1.77 → 0.45 |
| Soft objects | 4.5 | 4.2, or 3.5 at rest | step 0.99 → 0.63, or 0 at rest |
| Tumble | 3.3 | 3.4 | |
| Smoke | 2.7 | 2.1 | pressure 0.73 → 0.25 |
| Ocean | 2.6 | 2.5 | |

Drawing now takes most of the time in every demo except the ship. The demos lost their faster
drawing on purpose: they show how to use the library, and Gale is about physics.

### Trees

256 trees of 64 points, one step:

| Version | µs |
|---|---:|
| Connections worked out in every step | 150 |
| Connections kept in a buffer | 61 |
| Also visiting only the points that a branch carries | 43 |

The result of `rigged_tree_connect` held a `bool`, which can't be stored in a buffer. Callers had
no way to keep it.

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
- **The solver now lives in `solvers::gas_pressure`.** A pair of passes takes 155 instead of 148 µs
  there. The library can't store the result itself, because the compiler in wgpu rejects a texture
  parameter that a function writes to. It returns the pressure of two cells instead.
- **It then moved to `workgroup::scratch`,** like the rest of the library. The timings here are from
  before that move. Firefox and released wgpu can't run scratch memory yet, so the demos fall back
  there to the old passes over single cells. Those are deprecated.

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

Only the early exits, which are in the library, and the fire's light on the ground remain. The rest
sped up drawing in single demos and was removed. Their measurements may still help someone.

| Pass | Before | After | Change | Kept |
|---|---:|---:|---|---|
| Campfire, half resolution | 3500 | 1615 | Early exits, then double steps through empty space | Early exits |
| Campfire, blending | 906 | 438 | The same | Early exits |
| Soft objects | 3500 | 1640 | Shadow rays test only the parts that can block the lamp | No |
| Fire, march | 1950 | 1300 | Skip empty blocks | No |
| Fire, paint | 1770 | 450 | Light on the ground from a texture | Yes |
| Cannon smoke, march | 2470 | 990 | Skip empty blocks | No |
| Smoke, march | 890 | 770 | The same | No |

- **Early exits in `flame_sample`** changed the density at 60,000 random points by at most one part in
  a million.
- **The map of empty blocks** costs 64 µs for 64 × 96 × 64 cells and 190 µs for the ship's million. It
  pays when much of the view through the grid is empty. In the smoke demo it only breaks even.
- **For Nibe:** the map would work for any density texture, and so would a test that tells whether a
  sphere can block a soft shadow. The code is in the history of this branch, before "Remove the map
  of empty gas blocks from the demos" and "Remove the list of shadow-casting parts from the soft
  object demo".

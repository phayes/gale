# Performance log

Working notes for [issue 10](https://github.com/phayes/gale/issues/10): what was tried, what
it saved and what is left to try. Times are GPU microseconds on an Apple M1 Max unless
noted.

## State of the work

| Chunk | State |
|---|---|
| Prior art and ideas | First round done, listed below |
| Benchmark page: more effects, and effects at rest | Next |
| Same look, less work | Not started |
| Pressure in blocks | Not started |
| Rest | Not started |
| Shared collision grid | Not started |
| Other layouts and settings | Not started |
| Remaining ideas | Not started |

## Rules

- Measure before and after on the benchmark page. Keep only what pays.
- Do one untimed run first, then alternate the versions being compared.
- Commit each reviewed chunk to the local `performance` branch.

## Prior art

- **Indirect dispatches are dear in browsers.** The WebGPU solver
  [three-avbd](https://github.com/sbobyn/three-avbd/pull/146) measured about 8 µs for an
  indirect dispatch against 0.7 µs for a direct one on an M4 Max. Most of it is Chrome
  checking the arguments. Sleeping must therefore share one indirect dispatch among many
  objects.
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

- [ ] Pressure in 8 × 8 × 8 blocks in workgroup memory, shifted between passes.
- [ ] Multigrid or a coarse first solve for pressure.
- [ ] Shared collision grid for the shape list.
- [ ] Update grass less often by distance.
- [ ] Shear and bending every other step in cloth.
- [ ] Long ocean waves less often.
- [ ] 16-bit numbers.
- [ ] Sails: work out rest lengths and masses once.
- [ ] Grass contact: test the root's distance first.
- [ ] Soft objects: keep the rest shape's sums.
- [ ] Find out why a pressure pass is slow.
- [ ] Volume drawing: measure, skip empty space, fewer samples far away.
- [ ] Ropes: one lane per short rope.
- [ ] Hair: keep the strand in local variables.
- [ ] Water and snow: several steps in one dispatch.
- [ ] Rigging: solve ropes together and average.

### New

- [ ] Fewer pressure sweeps when the flow is calm, with the old pressure as a start. (Codex)
- [ ] Soft objects: the stretchy fit works out the rotation a second time. (Codex)
- [ ] Swirl push evaluates the same cells up to four times. Store the result once. (Codex)
- [ ] Fire and mist work out burning and settling twice per cell. (Codex)
- [ ] Fire fuel noise: skip it outside the reach of the source. (Codex)
- [ ] Sails: arrays for eight points per lane, but only two are used. (Codex)
- [ ] Ocean: five iterations to find the water under a point. Try two or three. (Codex)
- [ ] Ocean demo: foam, barrels and boat parts cost time when hidden. (Codex)
- [ ] Trees: rebuild the skeleton's fixed data once instead of every frame. (Codex)
- [ ] Cloth: a graph with fewer colours, or larger groups per lane.
- [ ] Smoke: step only the blocks around the smoke, as Operandi does.
- [ ] Grass: sort blades by place, so whole workgroups can skip.

## Bugs found on the way

- [ ] `ship_sails::move_sheet` adds up contact forces over the steps but keeps only the last rod's
  index, so one rod can receive the force of several. (Codex)
- [ ] `gas_grid.js::repeat` ignores `setSweeps`, so it times the full number of sweeps. (Codex)
- [ ] `mist_draw::collect` may run out of samples about 36 m along a level ray, short of the
  120 m horizon. (Codex, to check)

## Results

### Baseline, whole demos

`?profile` on any demo page times each pipeline and render pass over 240 frames of 1/60 s each.
At 1024 × 768 and two pixels per point, in ms per frame on `master` at `cc19e79`:

| Demo | Total | Largest costs |
|---|---:|---|
| Ship | 8.9 | sails 2.96, rigging 2.87, drawing 2.4 |
| Meadow | 7.6 | marching the campfire 3.7, scene 2.5 |
| Fire | 6.4 | pressure 2.16, march 1.97, paint 1.77 |
| Soft objects | 4.5 | drawing 3.5, step 0.98 |
| Tumble | 3.3 | drawing 2.1, smoke 1.1 |
| Smoke | 2.7 | march 0.93, pressure 0.73, paint 0.57 |
| Ocean | 2.6 | drawing 1.73, boat 0.33, barrels 0.13 |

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


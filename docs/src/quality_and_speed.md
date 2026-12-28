# Quality and speed

Gale's effects only have to look right. Nothing in your game depends on where exactly a rope hangs,
so you can trade accuracy for speed wherever nobody will notice. This page says which settings make
that trade, how low each can go and what to choose for things near and far.

All times are GPU times on an Apple M1 Max. Use them to compare settings, not to predict the speed
on another GPU. To measure your own, open the [benchmark](demo/benchmark.html) and click Run.

## Start here

Work down this list. The first points save the most.

1. **Skip what nobody sees.** Don't dispatch effects that are out of view or too far away, unless
   something in view depends on them.
2. **Let things rest.** See [below](#let-things-rest).
3. **Lower the steps per second**, or for gas the number of cells.
4. **Move distant things less often**, with a longer time step.
5. **Use fewer points, blades or cells** in the distance.

These settings are good starting points. Check the result in your own scene, at the distance and in
the wind that it will have.

| Effect | Setting | Near | Middle | Far |
|---|---|---:|---:|---:|
| [Ropes](reference/effects/rope.md) | Steps per second | 960 | 480 | 240 |
| [Cloth](reference/effects/cloth.md) | Steps per second | 600 | 360 | 240 |
| Large sails | Steps per second | 1200 | 600 | 360 |
| [Rigging](reference/effects/rigging.md) | Steps per second | 480 | 240 | 120 |
| [Rigged trees](reference/effects/rigged_tree.md) | Frames per step | 1 | 2 | 4 |
| [Smoke](reference/solvers/gas_pressure.md) and [mist](reference/effects/mist.md) | Pairs of block passes | 1 | 1 | 1 |
| [Fire](reference/effects/fire.md) that burns steadily | Pairs of block passes with a coarse grid | 1 | 1 | 1 |
| Explosions, and one second after | Pairs of block passes with a coarse grid | 2 | 2 | 2 |
| Smoke | Cells across a column 4 m wide | 96 | 64 | 48 |
| [Grass](reference/effects/grass.md) | Method | Single blades | [Grid](reference/effects/vegetation.md), 0.25 m | Grid, 0.5 m |

## Steps per second

Ropes, cloth and rigging move in many small steps per frame. With fewer steps, links stretch more
and swings change a little. Ropes and cloth stayed stable at every rate in these tables, but at some
point they look like rubber.

These ropes have 32 points, 7 cm apart. They hang from one end, start 30 degrees to one side and swing
for three seconds. "Longest link" is the worst stretch seen at ten moments per second. "Off" is the
mean distance from the same swing with 7680 steps per second. The time is for 256 ropes and one frame
of 1/60 s.

| Steps per second | Microseconds | Longest link | Off |
|---:|---:|---:|---:|
| 1920 | 55 | 0.3% too long | 2 cm |
| 960 | 35 | 1.2% | 2 cm |
| 480 | 25 | 4.7% | 3 cm |
| 360 | 23 | 8.9% | 4 cm |
| 240 | 20 | 20% | 6 cm |
| 120 | 17 | 70% | 23 cm |
| 60 | 16 | 211% | 96 cm |

The same test for 64 sheets of 32 by 16 points, 5 cm apart, held along one side and compared with 4800
steps per second. Here "Longest link" counts only the links that run down from the held side:

| Steps per second | Microseconds | Longest link | Off |
|---:|---:|---:|---:|
| 1200 | 532 | 0.6% too long | 0.6 cm |
| 600 | 297 | 2.3% | 0.8 cm |
| 360 | 205 | 5.3% | 1.4 cm |
| 240 | 162 | 9.8% | 2.3 cm |
| 120 | 116 | 31% | 6.2 cm |
| 60 | 93 | 102% | 19 cm |

Below 240 steps per second, both look like rubber. The links near the support stretch the most,
because they carry the rest. Long chains, heavy loads and strong wind need more steps.

Structures of poles and ropes have a hard limit. A thin pole may only turn a little in each step, or
it spins faster and faster. [`dynamics::rigid_body`](reference/dynamics/rigid_body.md) explains how
much. A pole 100 times as long as it is thick may turn 0.008 radians, so at 120 steps per second it must
turn slower than one radian per second. [`effects::rigging`](reference/effects/rigging.md) also lists
the gaps to expect at the joints. The demo's tall ship runs at 240 steps per second. In a rising wind,
she lost her masts at the same wind speed and lost about as many spars as at 480.

Always solve every constraint in every step. Solving the stiff diagonal links of a sheet only every
other step made it unstable.

## Smoke, fire and mist

**Cells matter most.** Halving the cell size takes eight times as many cells, and the thin curls
that you gain are easier to add while drawing.

| Smoke, 4 m × 6 m × 4 m | Microseconds per step |
|---|---:|
| 48 × 72 × 48 cells | 202 |
| 64 × 96 × 64 cells | 428 |
| 96 × 144 × 96 cells | 1580 |

**Pressure passes** keep the air from piling up.
[`solvers::gas_pressure`](reference/solvers/gas_pressure.md) provides them. The table shows the smoke demo with one pair of
block passes and different numbers of updates in each pass. "Left" is the part of the imbalance that
remains after a step. The time covers the whole frame, including drawing.

| Updates per pass | Microseconds | Left | Worst cell |
|---:|---:|---:|---:|
| 1 | 1844 | 114% | 54% |
| 2 | 1897 | 9% | 1.5% |
| 3 | 1889 | 5% | 0.8% |
| 4 | 1910 | 4% | 0.8% |
| 8 | 1983 | 3% | 0.8% |

Use 4. Fewer save almost nothing, and with 1 the smoke breaks apart. A fire needs a second pair and a
coarse grid while it explodes. A steady fire looks the same with one pair, which saved 0.4 ms of
3.1 ms per frame in the fire demo.

## Let things rest

An effect that has come to rest should cost almost nothing.
[`dynamics::rest`](reference/dynamics/rest.md) decides when something may sleep and when it has to
wake. Three settings control it:

| Setting | Start with | If it is too low | If it is too high |
|---|---|---|---|
| Speed below which something counts as still | 1 cm/s | Things never sleep | Things freeze visibly |
| Time it must be still | 0.5 s | A swing freezes at its highest point | Little time is saved |
| How far from a moving shape things wake | The distance the shape moves in a frame | Things react late | Too much stays awake |

A time of zero steps turns resting off.

How each effect rests:

| Effect | What sleeps |
|---|---|
| Ropes, cloth | A whole rope or sheet |
| Soft objects | A whole object, or a pile that touches |
| Rigging | The whole structure |
| Leaves and debris | Each one |
| Water, snow, sand and mud | Tiles of 8 × 8 cells in large grids, or the whole grid |
| Smoke and fire | The whole grid once the air is clear |
| Mist | The whole grid once all tracks have closed. Then draw only the undisturbed mist |
| Grass, plants, vegetation grids | Never. The wind moves them, and a step costs as little as a check |
| Trees | Whole trees in still air. In wind, step them less often |
| Sea | Never. Skip it while it is out of sight and nothing floats on it |
| Floating objects | Each one, on calm water. On waves, never |

## Distant things

Before you slow down rigged trees, let them keep the result of `rigged_tree_connect`. That makes
every step more than twice as fast, and nothing looks different.

Springs in Gale stay stable at any time step. Grass, plants and rigged trees can therefore take
one long step every few frames. Give each group its own turn, so that the work is spread evenly, and
pass the time since its last step.

Don't do that with ropes, cloth or gas. A longer step stretches the links and blurs the smoke. Give
them fewer steps or cells instead.

When you switch between two versions of an effect, blend them over half a second or switch while
nobody looks. A sudden change is more visible than either version.

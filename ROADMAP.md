# Roadmap

Your physics engine runs the gameplay. Gale adds the visual physics around it: grass
bends around a character, leaves blow about, water ripples. It is for effects made of
many cheap elements that react to a few moving shapes.

This page describes planned work, in order. It has no dates, and plans can
change. For what works today, read
[the book](https://phayes.github.io/gale/) and the source.

## What Gale is

- **Building blocks, not an engine.** Gale provides shader functions. Your
  application owns the buffers, dispatches, frame loop and rendering.
- **One-way.** A physics engine on the CPU owns the gameplay objects. They push effects
  around, and effects never push back.
- **Collision through signed distance fields.** A signed distance field gives
  the distance from any point to a surface. Gale does not accept triangle
  meshes. Converting them is a job for another tool, such as Pecania, a
  companion library for GPU meshes.
- **Speed before accuracy.** An effect has to look right, not match a measurement. Where
  the two conflict, the application chooses, with
  [settings](https://phayes.github.io/gale/quality_and_speed.html) whose cost and error are
  documented.
- **The simplest method that works.** Ropes, hair and cloth use XPBD, a method
  that moves points until their constraints are met. Grass, plants and rigged
  trees use damped springs, with one spring per joint in a rigged tree. Loose
  things, such as leaves and rain, need neither.
- **Little workgroup memory.** This fast memory is scarce, so solvers keep only
  what changes during a solve there.
- **General math goes in [Nibe](https://github.com/phayes/nibe).** Anything
  useful without physics belongs there.

## 1. Independent elements: done

Springs, particles, drag, wind, forces and contact, with demos of grass, leaves
and rain.

## 2. Connected elements: done

- Distance, bend and shape constraints, and the XPBD solver.
- Ropes, and cloth patches that fit in one workgroup.
- Plants, with one spring per stem or frond.
- Rigged trees, with several joints per branch, that output bone rotations.
- Demos of hair, ferns, a flag and a tree with a rope swing.

## 3. Surfaces that remember: done

- Water ripples and wakes.
- Footprints and tracks in snow, sand and mud.
- Vegetation grids, which let distant plants share one coarse grid instead of
  simulating every blade.
- Leaves that land on snow and float on water.
- Collision with distances stored in a grid, including what happens outside it.
- Demos of a pond, snow, a rock and a shared field of grass, where one moving
  shape disturbs grass, leaves, water and snow.

## 4. Smoke and fire: done

Without a fluid solver:

- Flames that lean with the wind and part around objects.
- Embers, pops and the hot air above a fire.
- Thin trails of smoke.
- A demo of a campfire that lights the scene at night and casts soft shadows.

With a 3D grid solver:

- Smoke that billows, swirls and curls around moving objects.
- A demo of a smoke column with a ball to drag through it.
- Ground mist that parts around moving objects, in a grid that follows the player.
- A demo of mist at sunrise with a figure to drag through it. It keeps more small curls
  behind the figure by undoing some of the solver's blur.
- Fireballs and large fires, whose hot gas swells and rolls upwards.
- A demo of a burning pool of fuel at dusk, with fireballs to set off.

Later, if something needs it: a grid that follows a rising fireball, hot gas that is lighter as well as
warmer, and sharper curls in the library instead of only in the mist demo. See the designs of the
[solver](docs/design/smoke_solver.md), [mist](docs/design/ground_mist.md),
[sharper curls](docs/design/sharper_curls.md) and [fire](docs/design/fireballs.md),
[issue 1](https://github.com/phayes/gale/issues/1) for smoke and [issue 2](https://github.com/phayes/gale/issues/2) for fire.

## 5. Open sea

Done:

- Wind waves with sharp crests and foam, from calm to storm.
- Boats and barrels that float, tilt and drift.
- A demo with a boat to steer.
- Ships with masts, taut ropes and sails that push the hull.
- A demo of a tall ship to trim and steer, whose masts, ropes and sails break in a storm.

The boats and the ship simulated in Gale are demos. In a game, the physics engine would own a
hull that matters to gameplay.

Next, add wakes and spray around boats. The ship's wake is only drawn, and disturbs nothing.
Breaking waves and splashes may follow, using a small 3D region of water around the camera.

## 6. Neighbours and swarms

- Finding nearby particles with a spatial grid. Large scenes need sorting and
  scanning across a whole dispatch, which belong in Nibe.
- Insect swarms, bird flocks and fish schools.

## 7. Soft objects: done

- Shape matching, which pulls a group of points back towards its original shape, for soft
  decorative objects of any size.
- A demo of a jelly, a ball, a cushion and a worm to throw around.

## 8. Working with a physics engine

Done:

- One list of moving balls, capsules and boxes that every effect can search, and the
  functions to search a list of your own.
- A Rust crate, `gale_host`, that packs the shapes for the GPU.
- A demo where grass, leaves and smoke react to shapes from Rapier.

Next, in no fixed order:

- [Reading results back](https://github.com/phayes/gale/issues/5) on the CPU, for games that ask for it.
- [Sending commands](https://github.com/phayes/gale/issues/6) that change an effect's state.
- Snow, sand and water that react to the same list. They need to know the underside of a
  shape and how much of a cell it fills.
- Complex shapes, such as statues, stored as grids of distances.
- Adapters that fill the list from Rapier, Jolt or Bevy.

See [issue 9](https://github.com/phayes/gale/issues/9) for the design.

## Across all stages: level of detail

Because gameplay never depends on an effect, distant effects can be much
cheaper. Gale should support full simulation nearby, less frequent updates or
shared fields further away, and simple wind animation in the distance.

**Anything at rest must cost almost nothing.** Every new effect needs a way to skip what has
stopped moving, or a documented reason why it can't. See
[issue 10](https://github.com/phayes/gale/issues/10).

## Later, if something needs it

- Particle fluids, such as splashes and pouring water.
- Granular materials, such as flowing sand.
- Cloth larger than one workgroup, and cloth that collides with itself.

## Not planned

- Gameplay physics, stacking or networked determinism. Use an engine such as
  Rapier or Jolt.
- Effects that push back on gameplay objects.
- Several interchangeable solvers, or learned ones.
- A rigid-body engine, with stacking and contacts between bodies. Gale moves stiff
  objects only as part of its own effects, such as boats.

## Background

The original
[design proposal](https://github.com/phayes/nibe/blob/master/docs/dev/roadmap_gale_physics.md)
records the early reasoning and research. Where it disagrees with this page,
follow this page.

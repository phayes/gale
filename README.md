<p align="center">
  <img src="misc/gale_logo.webp" alt="Gale logo: a weasel facing into the wind among blowing leaves" width="480">
</p>

# Gale

**Composable GPU visual physics for [WESL](https://wesl-lang.dev/) shaders.**

Gale is a library of shader functions for effects that respond physically to a
scene: grass that bends around a character, leaves in the wind, rain that
bounces, and a campfire that leans with every gust. You import functions into your own compute shaders. Your
application keeps control of the buffers, dispatches and rendering.

**Your physics engine runs the gameplay. Gale adds the visual physics around it.**
An engine such as Rapier or Jolt moves the characters, vehicles and crates on the CPU.
Each frame, you send their shapes to the GPU once, and effects such as grass, leaves and
smoke react to them. Effects never push back, so your game never waits for results from the GPU.

**[Explore a windy meadow](https://phayes.github.io/gale/demo/)**,
**[steer a boat through a storm](https://phayes.github.io/gale/demo/ocean.html)**,
**[sail a tall ship, or wreck her](https://phayes.github.io/gale/demo/ship.html)**,
**[stir a column of smoke](https://phayes.github.io/gale/demo/smoke.html)**,
**[set off a fireball](https://phayes.github.io/gale/demo/fire.html)**,
**[walk through morning mist](https://phayes.github.io/gale/demo/mist.html)**,
**[throw a jelly around](https://phayes.github.io/gale/demo/soft.html)** or
**[throw crates from a physics engine through grass, leaves and smoke](https://phayes.github.io/gale/demo/tumble.html)**
in a browser with WebGPU.

**Status:** early development. Expect breaking changes.

## Read the book

- [The Gale book](https://phayes.github.io/gale/): what Gale does, and
  a first shader.
- [Building a frame](https://phayes.github.io/gale/building_a_frame.html):
  units, the order of the steps, and limits on the time step.
- [Beside a physics engine](https://phayes.github.io/gale/physics_engine.html):
  how to send your game's moving shapes to every effect, and what it costs.
- [Ropes, cloth and plants](https://phayes.github.io/gale/connected_objects.html):
  which effect to choose, and how to set it up.
- [Water, tracks and fields of grass](https://phayes.github.io/gale/grids.html):
  effects that belong to a place, and grids that follow the player.
- [Open sea](https://phayes.github.io/gale/open_sea.html):
  waves to the horizon, and boats that float on them.
- [Tall ship](https://phayes.github.io/gale/tall_ship.html):
  masts, ropes and sails that drive a ship through the waves.
- [Smoke and fire](https://phayes.github.io/gale/smoke_and_fire.html):
  how to build and draw a campfire, billowing smoke, a fireball and ground mist.
- [Quality and speed](https://phayes.github.io/gale/quality_and_speed.html):
  which settings trade accuracy for speed, and how to let things rest.
- Reference: [collision](https://phayes.github.io/gale/reference/collision.html),
  [constraints](https://phayes.github.io/gale/reference/constraints.html),
  [dynamics](https://phayes.github.io/gale/reference/dynamics.html),
  [effects](https://phayes.github.io/gale/reference/effects.html),
  [fields](https://phayes.github.io/gale/reference/fields.html),
  [host](https://phayes.github.io/gale/reference/host.html) and
  [solvers](https://phayes.github.io/gale/reference/solvers.html).

## Use Gale

Gale builds on [Nibe](https://github.com/phayes/nibe) and
[workgroup](https://github.com/phayes/workgroup). Register all three packages
with the `wesl` compiler:

```rust
let mut resolver = wesl::resolver::StandardResolver::new("my_shaders");
for package in gale_gpu::shader_packages() {
    resolver.add_package(package);
}
```

Then import functions by module path:

```wesl
import gale_gpu::dynamics::spring::spring_from_stiffness;
```

To send shapes from a Rust physics engine, add the [`gale_host`](crates/gale_host) crate too.
It packs them into the layout that the shaders read, and depends on neither the engine nor the
graphics library.

Gale is tested with a [fork of wgpu](https://github.com/phayes/wgpu), at the commit
pinned in [`Cargo.toml`](Cargo.toml), and in Chrome. Released versions of wgpu are
not tested.

## See it move

[`examples/shaders/`](examples/shaders) holds complete compute shaders for grass,
leaves, rain, hair, ferns, a tree with a rope swing, a flag, a pond, snow, a rock and a
campfire that share a scene with one moving shape. Another set, whose names start with
`ocean_`, makes open sea with a boat and barrels. Those that start with `ship_` sail a tall
ship on the same sea. `smoke_step`, `smoke_light` and `smoke_draw` make a column of
billowing smoke. `fire_step`, `fire_light` and `fire_draw` make fireballs and a large fire,
and those that start with `mist_` make low mist. All three use `gas_passes` and `gas_balance`.
Those that start with `soft_` make a jelly and other soft objects to throw around.
Those that start with `tumble_` make grass, leaves and smoke that react to shapes from the
Rapier physics engine.
The [meadow](https://phayes.github.io/gale/demo/),
[ocean](https://phayes.github.io/gale/demo/ocean.html),
[tall ship](https://phayes.github.io/gale/demo/ship.html),
[smoke](https://phayes.github.io/gale/demo/smoke.html),
[fire](https://phayes.github.io/gale/demo/fire.html),
[mist](https://phayes.github.io/gale/demo/mist.html),
[soft object](https://phayes.github.io/gale/demo/soft.html) and
[physics engine](https://phayes.github.io/gale/demo/tumble.html) demos run them in a browser
that supports WebGPU. To run them from your own checkout:

```sh
cargo run --example link_demo
python3 -m http.server 4180 --bind 127.0.0.1 --directory demo
```

Then open <http://localhost:4180>, <http://localhost:4180/ocean.html>,
<http://localhost:4180/ship.html>, <http://localhost:4180/smoke.html>,
<http://localhost:4180/fire.html>, <http://localhost:4180/mist.html>,
<http://localhost:4180/soft.html> or <http://localhost:4180/tumble.html>. To time the effects on your GPU, open
<http://localhost:4180/benchmark.html> while nothing else is using it.

## AI Use

Gale makes heavy use of agentic-coding, but aims to avoid the pitfalls of "vibe-coding". We're still in the process of discovering the right balance between agent-led implementation, human-led architectural design, and rigorous code review. Regardless of the methods, the end-goal remains an extremely well-engineered, well-tested, robust, pleasant-to-use WESL package with good APIs and solid documentation. We expect to make mistakes and revise our approach here as part of this discovery process - please bear with us in this learning process.

A 1.0 version will not be released until we are totally satisfied with the quality of this project.

Contributors should be open and honest about any AI use, and work with us constructively on finding the right balance on AI / human coding workflows.


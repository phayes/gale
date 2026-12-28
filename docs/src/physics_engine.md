# Beside a physics engine

Your physics engine runs the gameplay, and Gale adds the visual physics around it. The engine
owns everything a player can win or lose by: characters, vehicles, crates. Gale owns what
only has to look right: grass, leaves, smoke, ripples, cloth. The engine pushes and Gale
reacts, never the other way round.

<figure class="gale-demo">
<iframe src="demo/tumble.html?embed" title="Gale demo: balls, boxes and a hammer from a physics engine tumble through grass, leaves and smoke" loading="lazy"></iframe>
<figcaption>

The [Rapier](https://rapier.rs) physics engine moves the shapes. Gale moves the grass, leaves
and smoke. Drag a shape to throw it, or [open the demo fullscreen](demo/tumble.html). It needs
a browser with WebGPU.

</figcaption>
</figure>

## How a frame works

| Where | What runs |
|---|---|
| CPU | Your game and its physics engine, usually at a fixed rate such as 60 steps per second |
| GPU | Gale's effects, then drawing |

1. The physics engine takes a step when one is due.
2. Your game lists the shapes that effects should see, with their positions and velocities.
3. It uploads the list with the rest of the frame's data.
4. Gale's effects run on the GPU, and you draw the frame.

Nothing comes back, so your game never waits for results from the GPU.

## Send the shapes

From Rust, the `gale_host` crate builds the list. It works with any physics engine and any
graphics library:

```rust
use gale_host::{SceneSolids, Solid3d};

// Keep one list and refill it each frame.
scene.clear();
for crate_body in &crates {
    scene.push(
        Solid3d::cuboid(crate_body.position, crate_body.orientation, [0.5, 0.5, 0.5]).with_motion(
            crate_body.velocity,
            crate_body.spin,
            crate_body.centre_of_mass,
        ),
    );
}
queue.write_buffer(&scene_buffer, 0, scene.as_bytes());
```

From another language, write the bytes yourself. [`host::scene`](reference/host/scene.md)
describes the layout, and the demo's
[`scene_solids.mjs`](https://github.com/phayes/gale/tree/master/demo/scene_solids.mjs) does it
in JavaScript.

## React to them

Declare the buffer in any group and binding you like. Every effect that needs a surface can
then ask for the nearest one:

```wesl
import gale_gpu::collision::contact::{ContactMaterial, contact_resolve_3d};
import gale_gpu::collision::surface::SurfaceSample_3d;
import gale_gpu::dynamics::particle::ParticleState_3d;
import gale_gpu::host::scene::{SceneSolids, scene_nearest_3d};

@group(1) @binding(0) var<storage, read> scene: SceneSolids;

// Keep a leaf out of the ground and out of every shape in the list.
fn collide(leaf: ParticleState_3d) -> ParticleState_3d {
    let ground = SurfaceSample_3d(leaf.position.y, vec3f(0.0, 1.0, 0.0), vec3f(0.0));
    let surface = scene_nearest_3d(&scene, leaf.position, 0.0, ground);
    return contact_resolve_3d(leaf, 0.02, surface, ContactMaterial(0.0, 0.6, 0.5, 0.1));
}
```

You own the ground. Here it is flat, but it can be any
[`SurfaceSample_3d`](reference/collision/surface.md#surfacesample_3d), such as one from a
height map.

For grass, leave the ground out and start with
[`surface_empty_3d`](reference/collision/surface.md#surface_empty_3d). A bent blade is often
nearer to the ground than to the shape beside it, and only the nearest surface counts.

### Bring your own buffer

`scene_nearest_3d` is a convenience. The same result takes a short loop over
[`solid_nearest_3d`](reference/collision/solid.md#solid_nearest_3d), which works on plain
values. Use the loop to:

- keep the shapes in a buffer with your own layout;
- skip some shapes, or mix in surfaces of your own;
- support Firefox and released versions of wgpu. They can't pass a pointer to a storage
  buffer, which `scene_nearest_3d` needs.

The demo's
[`tumble_solids`](https://github.com/phayes/gale/tree/master/examples/shaders/tumble_solids.wesl)
has both versions side by side.

## Get the motion right

- **Send what you draw.** If you blend positions between physics steps for smooth drawing, send
  the blended ones. Otherwise the grass parts beside the crate instead of under it.
- **Give the real velocity.** Take it from the engine. Without it, a shape pushes things out of
  the way but doesn't knock them away or drag them along.
- **Say where the centre of mass is.** Most engines report the velocity there, while Gale needs
  it at the centre of the shape. `with_motion` converts it.
- **Send one shape for each part.** A hammer is a capsule and a box that share a spin.
- **Teleport freely.** Send the new position with the engine's velocity, and nothing on the way
  is disturbed. Never work out a velocity from the distance between two frames. Check that your
  engine reports the new position at once. In Rapier, a body does, but its colliders only follow
  at the next step.
- **Use one set of units and right-handed axes.** Convert first if your engine is left-handed.

If an effect takes several steps in a frame, it should see the shapes where they were at each
step. Pass the time from the end of that step to the end of the frame as `seconds_ago`. Gale
then moves each shape back along its velocity and spin. This assumes steady motion, so it is
wrong for a shape that bounced within the frame. When that shows, upload one list for each step.

## Know the cost

With `scene_nearest_3d`, every blade, leaf and smoke cell checks the whole list, so the time grows
with its length. From about five shapes, use [`host::scene_grid`](reference/host/scene_grid.md)
instead. It notes once per frame which shapes are near each part of the scene, and every effect
then checks only those.

These are GPU times with the grid on an Apple M1 Max, in microseconds. The benchmark scatters its
shapes over the demo's field:

| Shapes | Filling the grid | 100,000 blades of grass | 100,000 leaves | Smoke, 48 × 48 × 48 cells |
|---:|---:|---:|---:|---:|
| 0 | 3 | 33 | 33 | 170 |
| 1 | 4 | 34 | 33 | 173 |
| 4 | 6 | 35 | 36 | 170 |
| 16 | 12 | 40 | 37 | 173 |
| 64 | 23 | 55 | 45 | 185 |

Without the grid, 64 shapes made grass and leaves take about three times as long. To save more:

- **Send only shapes near something that reacts.** A crate behind a wall still has to be uploaded
  and noted.
- **Say how near is near enough.** Start the search with `surface_empty_3d` and a small distance,
  such as twice the contact radius. Gale then skips most shapes after a quick check.

To measure your own GPU, open the [benchmark](demo/benchmark.html) and click Run.

## What doesn't fit yet

- Only balls, capsules and boxes, with sharp or rounded edges. For a complicated shape, store
  its distances in a grid, as [Building a frame](building_a_frame.md#surfaces) explains, and add
  it in your own loop.
- Ripples, and tracks in snow and sand, need to know more about a shape than its nearest surface.
  They can't use the list yet.

## Read the shaders

The demo's complete shaders are in the repository:

- [`tumble_solids`](https://github.com/phayes/gale/tree/master/examples/shaders/tumble_solids.wesl)
  searches the list of shapes.
- [`tumble_grass`](https://github.com/phayes/gale/tree/master/examples/shaders/tumble_grass.wesl)
  and [`tumble_leaves`](https://github.com/phayes/gale/tree/master/examples/shaders/tumble_leaves.wesl)
  bend the grass and knock the leaves about.
- [`tumble_smoke_step`](https://github.com/phayes/gale/tree/master/examples/shaders/tumble_smoke_step.wesl)
  moves the smoke, and
  [`tumble_smoke_draw`](https://github.com/phayes/gale/tree/master/examples/shaders/tumble_smoke_draw.wesl)
  draws it.
- [`tumble_draw`](https://github.com/phayes/gale/tree/master/examples/shaders/tumble_draw.wesl)
  draws everything else, taking the shapes from the same list.

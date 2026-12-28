# Smoke and fire

Use Gale to draw a candle, a smoking chimney or a campfire. You can sample the flame
and the rising air at any point without storing a grid of air velocities. For a campfire,
use the same wind to bend the flame and carry smoke and sparks downwind.

## Choose the parts

| To make | Use | You store |
|---|---|---|
| Flames | [`effects::flame`](reference/effects/flame.md) | One `FlameState` per flame |
| Embers, sparks and pops | [`effects::ember`][ember] | Particle state and temperature per ember |
| Thin smoke | [`effects::smoke`](reference/effects/smoke.md) | A position and an age per puff |
| Rising hot air | [`fields::plume`](reference/fields/plume.md) | No history between steps |
| Billowing smoke | [`solvers::gas`](reference/solvers/gas.md) | A 3D grid of air and smoke |
| Fireballs and large fires | [`effects::fire`](reference/effects/fire.md) | Fuel and used air in that grid |
| Ground mist | [`effects::mist`](reference/effects/mist.md) | A low 3D grid around the player |

[ember]: reference/effects/ember.md

A candle can use just the flame effect and a chimney just the smoke effect.
The campfire below uses the first four. The last three need a
[grid that simulates the air](#make-smoke-billow). Measure distances in metres, time in seconds and
temperatures in kelvin. The y axis points up.

## Update a campfire

Start each flame with a zeroed `FlameState` so it stands upright. Advance the wind
first, then update the fire once per simulation step.

1. Sample the wind halfway up the flame. If an object moves through the fire, add
   [`flame_push`](reference/effects/flame.md#flame_push) to that velocity. Pass the
   result to [`flame_step`](reference/effects/flame.md#flame_step) and save the new state.
2. Set up a [`Plume`](reference/fields/plume.md#plume), the column of hot air above the
   fire. Use the updated `state.lean.position` for `lean` and the flame's `rise_speed`
   for `speed`. Try the flame's radius for `radius` and 900 K for `heating`.
3. Pick a random number of [pops](reference/effects/ember.md#pops) once for the whole fire.
   Start a burst of embers for each pop.
4. At each ember, add [`plume_velocity`](reference/fields/plume.md#plume_velocity) to the
   local wind. Pass the sum as `medium_velocity` to
   [`particle_step_3d`](reference/dynamics/particle.md#particle_step_3d). At the new position,
   add [`plume_heating`](reference/fields/plume.md#plume_heating) to the surrounding air
   temperature. Use that air temperature in [`ember_cool`](reference/effects/ember.md#ember_cool).
5. Release smoke puffs at regular intervals. At each puff, add the wind and plume velocities
   and move the puff by that sum times the step length. Increase its age by the step length.

For both plume functions, subtract the centre of the fire from the sample position.
You can add the same upward velocity to the air that carries leaves over the fire.

## Draw flames

Draw solid objects first so you know which parts of the flame they hide.

1. For each pixel, find where the view ray enters and leaves the box around the flame.
   [`flame_bounds`](reference/effects/flame.md#flame_bounds) gives the box relative to
   the centre of the base. If you use `flame_part`, expand every side by `reach`.
2. Convert the depth buffer value to distance along the ray. Stop at the first solid
   object or the far side of the box, whichever comes first.
3. Sample the gas at regular intervals. If the flame parts around an object, sample at
   the point from `flame_part` and multiply the density by `share`. The
   [flame example](reference/effects/flame.md) shows how to accumulate light along the ray.
4. The example returns flame light in RGB and the fraction of background light that
   passes through in alpha. In linear colour, use `flame.rgb + flame.a * background`.

To save work, try drawing the flames at half resolution. When enlarging the result,
give more weight to nearby samples that stopped at a similar depth. This helps avoid
bright rims around objects. See the
[volume example](https://github.com/phayes/gale/tree/master/examples/shaders/volume.wesl)
for both passes.

Draw smoke puffs as soft ovals facing the camera and fast embers as short streaks.
For these shapes, alpha is opacity. Blend with `src * alpha + dst * (1 - alpha)`.

## Choose colours and brightness

For a glow driven by temperature, multiply the linear RGB from
[`blackbody_colour`](reference/effects/ember.md#blackbody_colour) by
[`blackbody_brightness`](reference/effects/ember.md#blackbody_brightness). Choose a
reference temperature from 800 to 6500 K where the brightness should be 1. For green
or blue flames, replace the colour and keep the brightness.

At 2000 K the glow is about 60 times as bright as at 1500 K. Use tone mapping to fit
that range on screen without losing detail in the centre. If orange turns yellow too
early, compress the brightest channel and scale the other two by the same factor.

## Light the scene

[`flame_light`](reference/effects/flame.md#flame_light) describes the fire as a small round
light that flickers and moves with the flames. Calculate it once per frame. Add its
`centre` to the world position of the flame's base, use its `radius` for soft shadows
and multiply your chosen brightness by `strength`. After a pop, brighten it briefly.
Exclude the fire's own logs from shadow casting so they don't block the light at its source.

## Cast shadows

If your engine has no shadows for the fire, use the distance functions that you already
have for collisions. Nibe's `light::soft_shadow` steps from a lit point towards the fire and
watches how closely it passes the objects. This gives soft edges that sharpen where an
object touches the ground.

At each step, return the smallest signed distance to the objects that cast shadows.
Distances are positive outside, zero on a surface and negative inside. In this example
`fire` is the world position of the flame's base. The loop allows 48 steps. If you
shorten it, any remaining path counts as clear, so a shadow can look too light.

```wesl
import gale_gpu::effects::flame::FlameLight;
import nibe_gpu::light::soft_shadow::{
    soft_shadow_begin, soft_shadow_done, soft_shadow_point, soft_shadow_step, soft_shadow_visibility,
};
import nibe_gpu::sdf::primitives::{sdf_capsule_3d, sdf_sphere};

// Replace this with your own objects. Take the smallest of their distances.
fn scene_distance(point: vec3f) -> f32 {
    let person = sdf_capsule_3d(point, vec3f(1.0, 0.3, 0.0), vec3f(1.0, 1.4, 0.0), 0.3);
    return min(person, sdf_sphere(point - vec3f(-1.5, 0.2, 0.5), 0.5));
}

// Returns 0 in full shadow and 1 in full light. Multiply the firelight at `point` by it.
fn fire_visibility(point: vec3f, fire: vec3f, light: FlameLight) -> f32 {
    let centre = fire + light.centre;
    let far = distance(point, centre);

    // Make the shortest step long enough to reach the fire within 48 steps. A ray that runs out of
    // steps counts as lit.
    var ray = soft_shadow_begin(point, centre, light.radius, 0.05, max(0.05, far / 47.0), far);
    for (var i = 0u; i < 48u && !soft_shadow_done(ray); i++) {
        ray = soft_shadow_step(ray, scene_distance(soft_shadow_point(ray)));
    }
    return soft_shadow_visibility(ray);
}
```

- **Leave out the fire's logs and stones**, and the ground if it is flat.
- **Only calculate shadows where the firelight is visible.** Skip them by day and far from
  the fire.
- **Skip rays that miss every object box.** Expand each box by the light's radius first.
  An object just beside the ray can still hide part of the light.
- **Work out one shadow per vertex for grass.** Many blades overlap on the screen, so one
  shadow per pixel costs much more.

Grass, leaves and other things without a distance function receive shadows but don't cast
them. If thin walls cast faint shadows, try shorter steps. A step longer than the wall
is thick can skip it entirely. The
[shadow example](https://github.com/phayes/gale/tree/master/examples/shaders/shadow.wesl)
uses a stored distance field for the rock and computes distances to the pond walls
and capsule directly.

## Keep it fast

- **Work out shared values once.** The light and the box around a flame are the same for
  every pixel.
- **Skip pixels that miss.** Most view rays never enter the box around a small fire.
- **Use fewer samples far away.** A distant fire covers few pixels and needs little detail.

## Make smoke billow

<figure class="gale-demo">
<iframe src="demo/smoke.html?embed" title="Gale demo: a column of smoke that curls around a moving ball" loading="lazy"></iframe>
<figcaption>

Drag the ball through the smoke.
[Open the demo fullscreen](demo/smoke.html). It needs a browser with WebGPU.

</figcaption>
</figure>

For smoke that billows and swirls, use [`solvers::gas`](reference/solvers/gas.md). It moves
smoke and heat through a box of 3D textures, in several passes per step. This costs far more
than a trail of puffs. The demo's box holds 64 × 96 × 64 cells and takes about 22 MB. One step
takes about 0.4 ms on an Apple M1 Max.

These example shaders make up the demo:

- [`smoke_step`](https://github.com/phayes/gale/tree/master/examples/shaders/smoke_step.wesl)
  moves the smoke and pushes the air.
- [`gas_passes`](https://github.com/phayes/gale/tree/master/examples/shaders/gas_passes.wesl)
  measures how the air turns and flows, and corrects its speed at the end of each step.
- [`gas_balance`](https://github.com/phayes/gale/tree/master/examples/shaders/gas_balance.wesl)
  finds the pressure that keeps the air from piling up.
- [`smoke_light`](https://github.com/phayes/gale/tree/master/examples/shaders/smoke_light.wesl)
  works out how much light reaches each part of the smoke.
- [`smoke_draw`](https://github.com/phayes/gale/tree/master/examples/shaders/smoke_draw.wesl)
  draws the smoke at half resolution and adds small curls that the grid can't hold.

`gas_balance` needs the WGSL language feature `unrestricted_pointer_parameters`, which Firefox and
released versions of wgpu lack. There, the demos use
[`gas_balance_slow`](https://github.com/phayes/gale/tree/master/examples/shaders/gas_balance_slow.wesl).
It takes about four times as long to find the pressure. It is deprecated and will be removed once
[wgpu supports the feature](https://github.com/gfx-rs/wgpu/issues/5158).

## Set off a fireball

<figure class="gale-demo">
<iframe src="demo/fire.html?embed" title="Gale demo: a large fire at dusk, with fireballs that roll up through its smoke" loading="lazy"></iframe>
<figcaption>

Drag the ball through the flames, or press Fireball.
[Open the demo fullscreen](demo/fire.html) if you can't see the button. It needs a browser with WebGPU.

</figcaption>
</figure>

A fireball or a burning pool of fuel is too thick and too violent for the flames at the start of this page.
[`effects::fire`](reference/effects/fire.md) burns fuel inside the same grid that carries the smoke. The heat makes
the gas swell and rise, and the soot in it glows.

- **Supply more fuel than the air can burn.** One unit of fuel needs all the oxygen in an equal mass of
  fresh air. Try 7 units, so that fuel is left to burn as the fireball rises and mixes with fresh air.
- **Let the gas swell.** The solver keeps the same amount of air flowing into each cell as out of it. Hot
  gas needs more to flow out. Subtract `FireStep.expansion` from the net outflow, the rate at which air leaves
  a cell minus the rate at which it enters, before you adjust the pressure. Without this, a fireball only rises, like
  hot smoke.
- **Adjust the pressure more thoroughly than for smoke.** Use the coarse grid of
  [`solvers::gas_pressure`](reference/solvers/gas_pressure.md). It has a quarter of the cells along each axis,
  which carries pressure quickly through the whole box. A pair of passes over the fine grid then refines the result. During an explosion, the demo does all of this twice per step. One
  second after the fuel supply of the last fireball ends, once is enough. Smoke needs one pair and no coarse grid.
- **Light the scene with the fire.** The demo adds up the glow in 96 blocks of the grid and treats each block as
  a small lamp. The lamps cast no shadows.
- **Choose the size of the box first.** The grid stays in place, so the fireball leaves through the top. Fade
  the smoke near the edges to hide them.

The demo's grid holds 64 × 96 × 64 cells of 0.18 m. One step takes about 0.8 ms on an Apple M1 Max, mostly
for the pressure. There is no blast wave, and fire doesn't spread to other objects. The
[design page](https://github.com/phayes/gale/blob/master/docs/design/fireballs.md) lists the other limits.

These example shaders make up the demo, together with
[`gas_passes`](https://github.com/phayes/gale/tree/master/examples/shaders/gas_passes.wesl) and
[`gas_balance`](https://github.com/phayes/gale/tree/master/examples/shaders/gas_balance.wesl), which it
shares with the smoke:

- [`fire_step`](https://github.com/phayes/gale/tree/master/examples/shaders/fire_step.wesl)
  adds and burns the fuel, moves the gas and pushes the air.
- [`fire_light`](https://github.com/phayes/gale/tree/master/examples/shaders/fire_light.wesl)
  finds the lamps and how much of their light reaches each part of the smoke.
- [`fire_draw`](https://github.com/phayes/gale/tree/master/examples/shaders/fire_draw.wesl)
  draws the fire, the smoke and the ground they light.

## Add ground mist

<figure class="gale-demo">
<iframe src="demo/mist.html?embed" title="Gale demo: low mist at sunrise that parts around a moving figure" loading="lazy"></iframe>
<figcaption>

Drag the figure through the mist.
[Open the demo fullscreen](demo/mist.html). It needs a browser with WebGPU.

</figcaption>
</figure>

Low mist can cover a whole landscape, but only the part near the player needs a simulation.
[`effects::mist`](reference/effects/mist.md) gives the density of mist that nothing has disturbed,
at any place and time. Draw that everywhere. Around the player, let
[`solvers::gas`](reference/solvers/gas.md) carry the mist through a wide, low grid, so that it parts
around moving objects and slowly closes behind them.

- **Move the grid with the player,** by whole cells. The introduction of
  [`effects::mist`](reference/effects/mist.md) explains how.
- **Push only disturbed mist.** Give `gas_lift` the difference from the normal density. With the
  whole density, the layer pours out through the sides of the grid.
- **Go easy on the swirl.** In calm air, `gas_swirl` turns rounding errors into ripples that spread
  through the whole layer. The demo uses it only where the air turns faster than once a second.
- **Undo the blur of moving the air.** Each step blurs the air and the mist a little, which smooths
  out curls. The demo estimates that blur and removes most of it, so the wake breaks into wisps. This
  is not in the library yet. See `sharpen_cell` and `sharpen_density` in
  [`mist_scene`](https://github.com/phayes/gale/tree/master/examples/shaders/mist_scene.wesl).
- **Let the mist glow towards the sun.** Multiply sunlight by `henyey_greenstein` from
  `nibe_gpu::light::medium`. A low sun also throws long shadows through the mist, which shows
  its shape.

The demo's grid holds 128 × 16 × 128 cells of 1/8 m. Objects stir the mist up to about 7 m from
the centre. One step takes about 0.5 ms on an Apple M1 Max. The ground should stay within about half
a metre of level across the grid.

These example shaders make up the demo, together with
[`gas_passes`](https://github.com/phayes/gale/tree/master/examples/shaders/gas_passes.wesl) and
[`gas_balance`](https://github.com/phayes/gale/tree/master/examples/shaders/gas_balance.wesl), which it
shares with the smoke:

- [`mist_step`](https://github.com/phayes/gale/tree/master/examples/shaders/mist_step.wesl)
  moves the grid and advances the mist by one step.
- [`mist_light`](https://github.com/phayes/gale/tree/master/examples/shaders/mist_light.wesl)
  works out how much sunlight reaches each part of the mist.
- [`mist_draw`](https://github.com/phayes/gale/tree/master/examples/shaders/mist_draw.wesl)
  draws the mist at half resolution.

## What the simple effects can't do

The flames, puffs and rising air at the start of this page miss the rolling motion of billowing smoke,
fireballs and flames taller than about 2 metres. Use the grid for those. You can part flames with
`flame_part` and slide smoke puffs along surfaces with `contact_project_3d`, but the
air behind an object doesn't swirl. No fire on this page spreads or burns objects.

//! Simulate grass bending in the wind and against moving shapes.
//!
//! Allocate 16 bytes per blade. Fill the buffer with zeros to start each blade upright and
//! at rest.

import gale_gpu::collision::surface::surface_empty_3d;
import gale_gpu::dynamics::spring::spring_from_stiffness;
import gale_gpu::effects::grass::{GrassContactLimits, GrassShape, grass_contact, grass_curve, grass_step};
import nibe_gpu::animation::spring::SpringState_vec2f;
import nibe_gpu::curve::bezier::quadratic_bezier_point_vec3f;
import package::breeze::baked_wind;
import package::scene::random;
import package::tumble_scene::{TumbleStep, field_radius, grass_cover};
import package::tumble_solids::touching_solid;

@group(0) @binding(0) var<uniform> settings: TumbleStep;
@group(0) @binding(1) var<storage, read_write> blades: array<SpringState_vec2f>;

// Test contact with a sphere of radius 1 cm at each point sampled on the blade.
const blade_radius = 0.01;

/// Returns the root position, orientation and length of blade `index` in a field of `count`
/// blades. These stay fixed as the blade bends. Blades are shorter near the clearing and field
/// edge.
@must_use
public fn tumble_blade(index: u32, count: u32) -> GrassShape {
    let place = random(index, 0u, 1u);
    let form = random(index, 0u, 2u);

    // Keep the 64 blades of a workgroup together in a square patch, so that they read the same
    // wind and shapes. Place the patches in a spiral, which spreads them evenly over the circular
    // field. They overlap enough to hide their edges.
    let patches = f32(count) / 64.0;
    let turn = 2.3999632 * f32(index / 64u);
    let centre = field_radius * sqrt((f32(index / 64u) + 0.5) / patches) * vec2f(cos(turn), sin(turn));
    let size = max(0.6, 2.7 * field_radius / sqrt(patches));
    let root = centre + (place.xy - 0.5) * size;
    let angle = 6.2831853 * form.x;
    return GrassShape(
        vec3f(root.x, 0.0, root.y),
        mix(0.22, 0.42, form.y) * mix(0.3, 1.0, grass_cover(root)),
        vec3f(cos(angle), 0.0, sin(angle)),
        vec3f(-sin(angle), 0.0, cos(angle)),
        vec3f(0.0, 1.0, 0.0),
    );
}

/// Returns true if the ground at blade `index` should stay bare. Skip that blade.
@must_use
public fn tumble_is_bare(index: u32, shape: GrassShape) -> bool {
    return grass_cover(shape.root.xz) <= random(index, 0u, 1u).z;
}

// Update one blade per invocation. Ignore extra invocations in the last workgroup.
@compute @workgroup_size(64)
fn step_grass(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&blades) {
        return;
    }
    let shape = tumble_blade(id.x, arrayLength(&blades));
    if tumble_is_bare(id.x, shape) {
        return;
    }

    // Scale the wind force with length so the same breeze bends short and long blades by the
    // same angle.
    let wind = baked_wind(shape.root + vec3f(0.0, 0.5 * shape.length, 0.0), settings.wind);
    let spring = spring_from_stiffness(70.0, 3.5, 1.0);
    var blade = grass_step(shape, blades[id.x], 4.0 * shape.length * wind, spring, settings.dt);

    // Check the blade at t = 0.6 before testing the tip. The first contact can move the tip.
    blade = touch_solids(shape, blade, 0.6);
    blade = touch_solids(shape, blade, 1.0);
    blades[id.x] = blade;
}

// Push the blade away from the nearest shape at `t`, from 0 at the root to 1 at the tip.
fn touch_solids(shape: GrassShape, blade: SpringState_vec2f, t: f32) -> SpringState_vec2f {
    // Omit the ground so it cannot hide a nearby shape when the blade bends low. Limit the
    // search to twice the contact radius to skip distant shapes.
    let point = quadratic_bezier_point_vec3f(grass_curve(shape, blade.position), t);
    let surface = touching_solid(point, 0.0, surface_empty_3d(2.0 * blade_radius));
    return grass_contact(shape, blade, t, blade_radius, surface, GrassContactLimits(0.2 * shape.length, 8.0));
}

//! Bend the grass in the breeze and around the shapes from the physics engine.
//!
//! Allocate 16 bytes per blade and start the buffer at zero for upright, stationary grass.

import gale_gpu::collision::surface::surface_empty_3d;
import gale_gpu::dynamics::spring::spring_from_stiffness;
import gale_gpu::effects::grass::{GrassContactLimits, GrassShape, grass_contact, grass_curve, grass_step};
import nibe_gpu::animation::spring::SpringState_vec2f;
import nibe_gpu::curve::bezier::quadratic_bezier_point_vec3f;
import package::breeze::baked_wind;
import package::scene::random;
import package::tumble_scene::{TumbleStep, field_radius, grass_cover};
import package::tumble_solids::nearest_solid;

@group(0) @binding(0) var<uniform> settings: TumbleStep;
@group(0) @binding(1) var<storage, read_write> blades: array<SpringState_vec2f>;

// Treat each contact sample as a sphere with a radius of 1 cm.
const blade_radius = 0.01;

/// Returns the fixed root, orientation and length for blade `index`. Blades get shorter
/// towards the clearing and the edge of the field.
@must_use
public fn tumble_blade(index: u32) -> GrassShape {
    let place = random(index, 0u, 1u);
    let form = random(index, 0u, 2u);

    // The square root spreads the roots evenly over the round field.
    let turn = 6.2831853 * place.x;
    let root = field_radius * sqrt(place.y) * vec2f(cos(turn), sin(turn));
    let angle = 6.2831853 * form.x;
    return GrassShape(
        vec3f(root.x, 0.0, root.y),
        mix(0.22, 0.42, form.y) * mix(0.3, 1.0, grass_cover(root)),
        vec3f(cos(angle), 0.0, sin(angle)),
        vec3f(-sin(angle), 0.0, cos(angle)),
        vec3f(0.0, 1.0, 0.0),
    );
}

/// Returns true if blade `index` grows on bare ground and should be left out.
@must_use
public fn tumble_is_bare(index: u32, shape: GrassShape) -> bool {
    return grass_cover(shape.root.xz) <= random(index, 0u, 1u).z;
}

// Update one blade per invocation. The last workgroup may extend past the buffer.
@compute @workgroup_size(64)
fn step_grass(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&blades) {
        return;
    }
    let shape = tumble_blade(id.x);
    if tumble_is_bare(id.x, shape) {
        return;
    }

    // Scale the push by blade length so short and long blades bend through the same angle.
    let wind = baked_wind(shape.root + vec3f(0.0, 0.5 * shape.length, 0.0), settings.wind);
    let spring = spring_from_stiffness(70.0, 3.5, 1.0);
    var blade = grass_step(shape, blades[id.x], 4.0 * shape.length * wind, spring, settings.dt);

    // Resolve contact at t = 0.6 first, since it can move the tip before the second test.
    blade = touch_solids(shape, blade, 0.6);
    blade = touch_solids(shape, blade, 1.0);
    blades[id.x] = blade;
}

// Push the blade out of the nearest shape at curve position `t`.
fn touch_solids(shape: GrassShape, blade: SpringState_vec2f, t: f32) -> SpringState_vec2f {
    // Leave out the ground. A bent blade can be nearer to it than to the shape beside it.
    // Ignoring shapes beyond twice the contact radius makes the search faster.
    let point = quadratic_bezier_point_vec3f(grass_curve(shape, blade.position), t);
    let surface = nearest_solid(point, 0.0, surface_empty_3d(2.0 * blade_radius));
    return grass_contact(shape, blade, t, blade_radius, surface, GrassContactLimits(0.2 * shape.length, 8.0));
}

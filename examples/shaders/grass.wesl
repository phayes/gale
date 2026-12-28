//! Bend a field of grass in the wind and around a moving capsule and a rock.
//!
//! Allocate 16 bytes per blade and start the buffer at zero for upright, stationary
//! grass. Both simulation and drawing recover each blade's shape from its index.

import gale_gpu::collision::surface::{SurfaceSample_3d, surface_nearest_3d};
import gale_gpu::dynamics::spring::{SpringParams, spring_from_stiffness};
import gale_gpu::effects::grass::{GrassContactLimits, GrassShape, grass_contact, grass_curve, grass_step};
import nibe_gpu::animation::spring::SpringState_vec2f;
import nibe_gpu::curve::bezier::quadratic_bezier_point_vec3f;
import package::breeze::scene_wind;
import package::rock::rock_surface;
import package::scene::{Scene, capsule_surface, field_size, meadow_share, random};

@group(0) @binding(0) var<uniform> scene: Scene;
@group(0) @binding(1) var<storage, read_write> blades: array<SpringState_vec2f>;

// Treat each contact sample as a sphere with a radius of 1 cm.
const blade_radius = 0.01;

// For a blade of average length and mass 1, a steady horizontal wind of 12 m/s shifts the
// resting tip by 1.5 * 12 / 60 = 0.3 m, or 0.6 of the blade length.
const stiffness = 60.0;
const damping = 3.0;

/// Multiply wind velocity by this rate per second to get an average blade's acceleration.
public const wind_drag_rate = 1.5;
/// Mean blade length in metres, also used for meadow samples.
public const average_blade_length = 0.5;

/// Returns the spring settings shared by individual blades and meadow samples.
@must_use
public fn grass_spring() -> SpringParams {
    return spring_from_stiffness(stiffness, damping, 1.0);
}

/// A square piece of the field that 64 blades share. One workgroup updates all of them, so it can
/// skip a patch without looking at its blades.
struct Patch {
    /// Centre in x and z, in metres.
    centre: vec2f,
    /// Length of the sides in metres.
    size: f32,
}

// Return the patch of blade `index` in a field of `count` blades. Neighbouring patches overlap
// enough to hide their edges.
fn blade_patch(index: u32, count: u32) -> Patch {
    // Multiples of these fractions of 2^32 spread the centres evenly for any number of patches.
    let place = vec2f((index / 64u) * vec2u(3242174889u, 2447445413u)) / 4294967296.0;
    let size = max(1.0, 1.5 * field_size / sqrt(f32(count) / 64.0));
    return Patch((place - 0.5) * field_size, size);
}

/// Returns the fixed root, orientation and length for blade `index` in a field of `count` blades.
/// Separate random draws keep placement independent of length and facing.
@must_use
public fn blade_shape(index: u32, count: u32) -> GrassShape {
    let grass_patch = blade_patch(index, count);
    let place = grass_patch.centre + (random(index, 0u, 1u).xy - 0.5) * grass_patch.size;
    let form = random(index, 0u, 2u);
    let angle = 6.2831853 * form.x;
    return GrassShape(
        vec3f(place.x, 0.0, place.y),
        mix(0.35, 0.65, form.y),
        vec3f(cos(angle), 0.0, sin(angle)),
        vec3f(-sin(angle), 0.0, cos(angle)),
        vec3f(0.0, 1.0, 0.0),
    );
}

// Update one blade per invocation. The last workgroup may extend past the buffer.
@compute @workgroup_size(64)
fn step_grass(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&blades) {
        return;
    }

    // Skip the whole patch when the meadow grid supplies the entire bend of all its blades. The
    // nearest corner lies half a diagonal closer to the camera than the centre.
    let grass_patch = blade_patch(id.x, arrayLength(&blades));
    let centre = vec3f(grass_patch.centre.x, 0.0, grass_patch.centre.y);
    let to_camera = scene.camera - centre;
    let reach = min(0.7071068 * grass_patch.size / max(length(to_camera), 1e-6), 1.0);
    if meadow_share(scene, centre + reach * to_camera) >= 1.0 {
        return;
    }
    let shape = blade_shape(id.x, arrayLength(&blades));

    // Sample wind halfway up the upright blade. Scale the acceleration by blade length so the
    // same steady wind bends short and long blades through the same angle.
    let wind = scene_wind(scene, shape.root + vec3f(0.0, 0.5 * shape.length, 0.0));
    let pull = wind_drag_rate * shape.length / average_blade_length * wind;
    var blade = grass_step(shape, blades[id.x], pull, grass_spring(), scene.dt);

    // No part of a blade is further from its root than its length. Skip contact if nothing is that
    // near. Otherwise resolve contact at t = 0.6 first, since it can move the tip before the second
    // test.
    if nearest_object(shape.root).distance <= shape.length + blade_radius {
        blade = touch_objects(shape, blade, 0.6);
        blade = touch_objects(shape, blade, 1.0);
    }
    blades[id.x] = blade;
}

// Sample the capsule or the rock, if enabled, whichever has the smaller signed distance. The
// capsule wins a tie.
fn nearest_object(point: vec3f) -> SurfaceSample_3d {
    let capsule = capsule_surface(scene, point);
    if scene.has_rock == 0u {
        return capsule;
    }
    return surface_nearest_3d(capsule, rock_surface(point));
}

// Update the blade at curve position `t`.
fn touch_objects(shape: GrassShape, blade: SpringState_vec2f, t: f32) -> SpringState_vec2f {
    // Rebuild the curve after each contact so the next sample uses the new bend.
    let surface = nearest_object(quadratic_bezier_point_vec3f(grass_curve(shape, blade.position), t));
    let limits = GrassContactLimits(0.2 * shape.length, 8.0);
    return grass_contact(shape, blade, t, blade_radius, surface, limits);
}

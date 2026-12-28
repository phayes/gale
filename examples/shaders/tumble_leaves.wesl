//! Let fallen leaves lie in the clearing until a shape from the physics engine kicks them
//! away. A leaf that leaves the field falls from the sky again.
//!
//! Allocate 48 bytes per leaf. The first update scatters the leaves, so the buffer can start
//! at zero.

import gale_gpu::collision::contact::{ContactMaterial, contact_resolve_3d};
import gale_gpu::collision::surface::SurfaceSample_3d;
import gale_gpu::dynamics::particle::{ParticleState_3d, plate_step};
import nibe_gpu::transforms::quaternion::{quat_apply_rotation_vector, quat_rotate};
import package::breeze::baked_wind;
import package::scene::{gravity, random};
import package::tumble_scene::{TumbleStep, clearing, field_radius};
import package::tumble_solids::nearest_solid;

/// A leaf that moves through the air and lands flat.
public struct TumbleLeaf {
    /// Centre in the world and velocity in metres per second.
    motion: ParticleState_3d,
    /// Unit quaternion that rotates the leaf's y axis into its surface normal.
    orientation: vec4f,
}

@group(0) @binding(0) var<uniform> settings: TumbleStep;
@group(0) @binding(1) var<storage, read_write> leaves: array<TumbleLeaf>;

// Approximate the leaf as a sphere of this radius in metres for contact.
const leaf_radius = 0.02;

// Place a leaf at rest above the clearing, lying flat and facing a random way.
fn new_leaf(index: u32, height: f32) -> TumbleLeaf {
    let place = random(index, settings.frame, 3u);
    let turn = 6.2831853 * place.x;
    let away = 2.3 * sqrt(place.y) * vec2f(cos(turn), sin(turn));
    let position = vec3f(clearing.x + away.x, height, clearing.y + away.y);
    let facing = quat_apply_rotation_vector(vec4f(0.0, 0.0, 0.0, 1.0), vec3f(0.0, 6.2831853 * place.z, 0.0));
    return TumbleLeaf(ParticleState_3d(position, vec3f(0.0)), facing);
}

@compute @workgroup_size(64)
fn step_leaves(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&leaves) {
        return;
    }
    if settings.frame == 0u {
        leaves[id.x] = new_leaf(id.x, leaf_radius);
        return;
    }
    var leaf = leaves[id.x];
    if length(leaf.motion.position.xz) > field_radius {
        leaves[id.x] = new_leaf(id.x, mix(2.5, 4.5, random(id.x, settings.frame, 4u).x));
        return;
    }

    // Shelter the last half metre above the ground so leaves can settle.
    let shelter = smoothstep(leaf_radius, 0.5, leaf.motion.position.y);
    let wind = shelter * baked_wind(leaf.motion.position, settings.wind);
    let normal = quat_rotate(leaf.orientation, vec3f(0.0, 1.0, 0.0));
    leaf.motion = plate_step(leaf.motion, gravity, wind, normal, 8.0, 0.8, settings.dt);

    // Collide with the ground or the nearest shape.
    let point = leaf.motion.position;
    let ground = SurfaceSample_3d(point.y, vec3f(0.0, 1.0, 0.0), vec3f(0.0));
    let surface = nearest_solid(point, 0.0, ground);
    let landed = surface.distance < 2.0 * leaf_radius;
    leaf.motion = contact_resolve_3d(leaf.motion, leaf_radius, surface, ContactMaterial(0.0, 0.6, 0.5, 0.1));

    // Tumble in the air. Near a surface, turn whichever face is closer to flat towards it.
    var spin = 1.2 * cross(normal, wind - leaf.motion.velocity) + 3.0 * (random(id.x, 0u, 5u) - 0.5);
    if landed {
        let upright = select(-1.0, 1.0, dot(normal, surface.normal) >= 0.0);
        spin = 8.0 * cross(normal, upright * surface.normal);
    }
    leaf.orientation = quat_apply_rotation_vector(leaf.orientation, spin * settings.dt);
    leaves[id.x] = leaf;
}

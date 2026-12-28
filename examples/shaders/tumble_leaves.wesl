//! Simulate fallen leaves that moving shapes can kick into the air. Leaves that drift
//! outside the field fall back over the clearing.
//!
//! Allocate 48 bytes per leaf. You can start with a zeroed buffer because the first update
//! places the leaves.

import gale_gpu::collision::contact::{ContactMaterial, contact_resolve_3d};
import gale_gpu::collision::surface::SurfaceSample_3d;
import gale_gpu::dynamics::particle::{ParticleState_3d, plate_step};
import nibe_gpu::transforms::quaternion::{quat_apply_rotation_vector, quat_rotate};
import package::breeze::baked_wind;
import package::scene::{gravity, random};
import package::tumble_scene::{TumbleStep, clearing, field_radius};
import package::tumble_solids::{has_solid_near, touching_solid};

/// A leaf's motion and orientation as it tumbles and settles.
public struct TumbleLeaf {
    /// Centre in world coordinates in metres and velocity in metres per second.
    motion: ParticleState_3d,
    /// Unit quaternion that turns the leaf's local y axis into the direction perpendicular
    /// to its face.
    orientation: vec4f,
}

@group(0) @binding(0) var<uniform> settings: TumbleStep;
@group(0) @binding(1) var<storage, read_write> leaves: array<TumbleLeaf>;

// For collisions, treat each leaf as a sphere of this radius in metres.
const leaf_radius = 0.02;
// Leaves that slide over the ground more slowly than this stop, in metres per second.
const rest_speed = 0.02;

// Start the leaf flat and at rest over the clearing. Choose a random turn about the vertical
// axis.
fn new_leaf(index: u32, height: f32) -> TumbleLeaf {
    let place = random(index, settings.frame, 3u);
    let turn = 6.2831853 * place.x;
    let away = 2.3 * sqrt(place.y) * vec2f(cos(turn), sin(turn));
    let position = vec3f(clearing.x + away.x, height, clearing.y + away.y);
    let facing = quat_apply_rotation_vector(vec4f(0.0, 0.0, 0.0, 1.0), vec3f(0.0, 6.2831853 * place.z, 0.0));
    return TumbleLeaf(ParticleState_3d(position, vec3f(0.0)), facing);
}

// Return whether the leaf lies flat on the ground. Allow a gap of 2 mm for rounding, which is too
// small to see if a leaf stops at the top of a bounce.
fn is_flat(leaf: TumbleLeaf) -> bool {
    let normal = quat_rotate(leaf.orientation, vec3f(0.0, 1.0, 0.0));
    return leaf.motion.position.y < leaf_radius + 0.002 && abs(normal.y) > 0.999;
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

    // A leaf that rests lies flat on the ground and has no velocity at all. Leave it until a shape
    // comes near. The wind doesn't reach that low.
    let is_still = all(leaf.motion.velocity == vec3f(0.0));
    if is_still && is_flat(leaf) && !has_solid_near(leaf.motion.position) {
        return;
    }

    // Reduce wind in the lowest half metre so leaves can settle.
    let shelter = smoothstep(leaf_radius, 0.5, leaf.motion.position.y);
    let wind = shelter * baked_wind(leaf.motion.position, settings.wind);
    let normal = quat_rotate(leaf.orientation, vec3f(0.0, 1.0, 0.0));
    leaf.motion = plate_step(leaf.motion, gravity, wind, normal, 8.0, 0.8, settings.dt);

    // Choose one contact surface from the ground and the moving shapes.
    let point = leaf.motion.position;
    let ground = SurfaceSample_3d(point.y, vec3f(0.0, 1.0, 0.0), vec3f(0.0));
    let surface = touching_solid(point, 0.0, ground);
    let landed = surface.distance < 2.0 * leaf_radius;
    leaf.motion = contact_resolve_3d(leaf.motion, leaf_radius, surface, ContactMaterial(0.0, 0.6, 0.5, 0.1));

    // Let the leaf tumble in flight. Near a surface, turn it the shorter way to lie flat.
    var spin = 1.2 * cross(normal, wind - leaf.motion.velocity) + 3.0 * (random(id.x, 0u, 5u) - 0.5);
    if landed {
        let upright = select(-1.0, 1.0, dot(normal, surface.normal) >= 0.0);
        spin = 8.0 * cross(normal, upright * surface.normal);

        // Stop a slow leaf that lies flat on the ground.
        if is_flat(leaf) && length(leaf.motion.velocity) < rest_speed {
            leaf.motion.velocity = vec3f(0.0);
        }
    }
    leaf.orientation = quat_apply_rotation_vector(leaf.orientation, spin * settings.dt);
    leaves[id.x] = leaf;
}

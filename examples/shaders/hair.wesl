//! Grow short hair on top of the capsule and let it swing as the capsule moves.
//!
//! Each invocation updates one strand in the storage buffer. Allocate 32 bytes per
//! point and zero the buffer to start with straight hair.

import gale_gpu::collision::contact::contact_project_3d;
import gale_gpu::constraints::bend::{PointTriple_3d, bend_xpbd_3d};
import gale_gpu::constraints::distance::{PointPair_3d, distance_xpbd_3d};
import gale_gpu::dynamics::particle::{ParticleState_3d, particle_step_3d};
import nibe_gpu::rand::sample::sphere_direction;
import package::breeze::scene_wind;
import package::scene::{Scene, gravity, past_capsule_surface, random};

@group(0) @binding(0) var<uniform> scene: Scene;
@group(0) @binding(1) var<storage, read_write> hair_points: array<ParticleState_3d>;

/// Number of points in each strand. The first is the root. Match this value in
/// `demo/main.js`.
public const points_per_strand = 12u;

const spacing = 0.035;
const inverse_mass = 1000.0;
const bend_compliance = 2.0;
const wind_drag_rate = 3.0;
const hair_radius = 0.004;
const steps_per_frame = 8u;

// Keep this strand in a private array so each step can reuse it without reading the buffer again.
var<private> strand: array<ParticleState_3d, points_per_strand>;

// Returns the outward direction at the strand's root on the rounded top of the capsule.
fn root_direction(strand: u32) -> vec3f {
    let direction = sphere_direction(random(strand, 0u, 11u).xy);
    return normalize(vec3f(direction.x, abs(direction.y) + 0.15, direction.z));
}

// Update one strand. The buffer stores offsets from the centre of the capsule's upper
// end at the end of the frame.
@compute @workgroup_size(64)
fn step_hair(@builtin(global_invocation_id) id: vec3u) {
    let base = id.x * points_per_strand;
    if base + points_per_strand > arrayLength(&hair_points) {
        return;
    }
    let outward = root_direction(id.x);
    let root = outward * scene.capsule_radius;
    let wind = scene_wind(scene, scene.capsule_b + root);
    let dt = scene.dt / f32(steps_per_frame);

    // Start new strands straight. Subtract the capsule's movement from existing offsets
    // so the hair keeps its world position as the capsule moves.
    for (var i = 1u; i < points_per_strand; i++) {
        var state = hair_points[base + i];
        if all(state.position == vec3f(0.0)) {
            state.position = root + outward * (spacing * f32(i));
        }
        state.position -= scene.capsule_velocity * scene.dt;
        strand[i] = state;
    }

    for (var step = 1u; step <= steps_per_frame; step++) {
        // Fix the root and a point just below it to set the direction of growth.
        let seconds_ago = scene.dt - f32(step) * dt;
        let moved_root = root - scene.capsule_velocity * seconds_ago;
        var a = moved_root - outward * spacing;
        var b = moved_root;
        var weights = vec3f(0.0, 0.0, inverse_mass);

        // Slide a window of three points from root to tip. Once the next two points are
        // solved, the first point can be stored.
        for (var i = 1u; i < points_per_strand; i++) {
            let state = strand[i];
            let velocity = particle_step_3d(state, gravity, wind, wind_drag_rate, dt).velocity;
            let c = state.position + velocity * dt;
            let bent = bend_xpbd_3d(PointTriple_3d(a, b, c), weights, bend_compliance, dt);
            let linked = distance_xpbd_3d(PointPair_3d(bent.b, bent.c), weights.yz, spacing, 0.0, dt);
            if i >= 3u {
                finish_point(i - 2u, bent.a, seconds_ago, dt);
            }
            a = linked.a;
            b = linked.b;
            weights = vec3f(weights.yz, inverse_mass);
        }
        finish_point(points_per_strand - 2u, a, seconds_ago, dt);
        finish_point(points_per_strand - 1u, b, seconds_ago, dt);
    }

    // Keep the root for drawing.
    hair_points[base].position = root;
    for (var i = 1u; i < points_per_strand; i++) {
        hair_points[base + i] = strand[i];
    }
}

// Keeps a solved point out of the capsule, then stores its position and velocity.
fn finish_point(point: u32, solved: vec3f, seconds_ago: f32, dt: f32) {
    let surface = past_capsule_surface(scene, scene.capsule_b + solved, seconds_ago);
    strand[point] = contact_project_3d(solved, strand[point].position, hair_radius, surface, 0.2, 0.02, dt);
}

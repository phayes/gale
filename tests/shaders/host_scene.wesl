// Let loose particles collide with the ground and every shape in a shared list.

import gale_gpu::collision::contact::{ContactMaterial, contact_resolve_3d};
import gale_gpu::collision::surface::SurfaceSample_3d;
import gale_gpu::dynamics::particle::ParticleState_3d;
import gale_gpu::host::scene::{SceneSolids, scene_nearest_3d};

// Use a group of its own to show that the application chooses where the list goes.
@group(1) @binding(3) var<storage, read> scene: SceneSolids;
@group(0) @binding(0) var<storage, read_write> particles: array<ParticleState_3d>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&particles) {
        return;
    }
    let particle = particles[id.x];
    let ground = SurfaceSample_3d(particle.position.y, vec3f(0.0, 1.0, 0.0), vec3f(0.0));
    let surface = scene_nearest_3d(&scene, particle.position, 0.0, ground);
    particles[id.x] = contact_resolve_3d(particle, 0.04, surface, ContactMaterial(0.2, 0.5, 0.3, 0.04));
}

// Collide particles with the few shapes noted for their part of the scene. Particles far from
// any shape skip the test.

import gale_gpu::collision::contact::{ContactMaterial, contact_resolve_3d};
import gale_gpu::collision::surface::surface_empty_3d;
import gale_gpu::dynamics::particle::ParticleState_3d;
import gale_gpu::host::scene::SceneSolids;
import gale_gpu::host::scene_grid::{
    SceneGrid,
    scene_grid_first_word,
    scene_grid_nearest_3d,
    scene_grid_outside,
    scene_grid_word
};

@group(0) @binding(0) var<storage, read_write> particles: array<ParticleState_3d>;
@group(0) @binding(1) var<uniform> grid: SceneGrid;
@group(0) @binding(2) var<storage, read> scene: SceneSolids;
@group(0) @binding(3) var<storage, read> near: array<u32>;
@group(0) @binding(4) var<storage, read_write> near_out: array<u32>;

@compute @workgroup_size(64)
fn note_shapes(@builtin(global_invocation_id) id: vec3u) {
    if id.x < arrayLength(&near_out) {
        near_out[id.x] = scene_grid_word(&scene, grid, id.x);
    }
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&particles) {
        return;
    }
    let particle = particles[id.x];
    let word = scene_grid_first_word(grid, particle.position);
    if grid.words == 1u && word != scene_grid_outside && near[word] == 0u {
        return;
    }
    let nothing = surface_empty_3d(grid.reach);
    let surface = scene_grid_nearest_3d(&scene, grid, &near, particle.position, 0.0, nothing);
    particles[id.x] = contact_resolve_3d(particle, 0.04, surface, ContactMaterial(0.2, 0.5, 0.3, 0.04));
}

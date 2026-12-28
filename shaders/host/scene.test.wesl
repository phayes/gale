// Three balls of radius 1 start at x = 10, 20 and 30. Their z velocities of 1, 2 and 3
// identify the selected ball. Check both the storage pointer and the explicit loop against
// the same expected values.

import gale_gpu::collision::solid::solid_nearest_3d;
import gale_gpu::collision::surface::{SurfaceSample_3d, surface_empty_3d};
import gale_gpu::host::scene::{SceneSolids, scene_nearest_3d};

@group(1) @binding(0) var<storage, read_write> words: array<u32>;
@group(1) @binding(1) var<storage, read> scene: SceneSolids;

// Write the count at byte 0 and three 80-byte records starting at byte 16. Keeping all three
// records lets the tests vary the count independently of the buffer size.
fn fill(count: u32) {
    words[0] = count;
    for (var i = 0u; i < 3u; i++) {
        let start = 4u + 20u * i;
        let number = f32(i + 1u);
        words[start] = bitcast<u32>(10.0 * number);
        words[start + 3u] = bitcast<u32>(1.0);
        words[start + 7u] = bitcast<u32>(1.0);
        words[start + 14u] = bitcast<u32>(number);
    }
}

fn fill_none(@builtin(local_invocation_index) lane: u32) {
    if lane == 0u {
        fill(0u);
    }
}

fn fill_two(@builtin(local_invocation_index) lane: u32) {
    if lane == 0u {
        fill(2u);
    }
}

fn fill_too_many(@builtin(local_invocation_index) lane: u32) {
    if lane == 0u {
        fill(1000u);
    }
}

fn with_loop(point: vec3f, seconds_ago: f32, initial: SurfaceSample_3d) -> SurfaceSample_3d {
    var nearest = initial;
    for (var i = 0u; i < min(scene.count, arrayLength(&scene.solids)); i++) {
        nearest = solid_nearest_3d(scene.solids[i], point, seconds_ago, nearest);
    }
    return nearest;
}

// A z velocity of 9 distinguishes the starting surface from all three balls.
fn other(distance: f32) -> SurfaceSample_3d {
    return SurfaceSample_3d(distance, vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 9.0));
}

// A zero count must preserve the starting surface even at the centre of the first ball.
@buffer(words, 64u, 0u)
@buffer_view(scene, words)
@setup(fill_none)
@expects(vec4f(50.0, 9.0, 50.0, 9.0))
fn test_empty_list() -> vec4f {
    let point = vec3f(10.0, 0.0, 0.0);
    let ours = scene_nearest_3d(&scene, point, 0.0, other(50.0));
    let loops = with_loop(point, 0.0, other(50.0));
    return vec4f(ours.distance, ours.velocity.z, loops.distance, loops.velocity.z);
}

// The count excludes the third ball even though it touches the point. The second ball is
// nearest at 31 − 20 − 1 = 10.
@buffer(words, 64u, 0u)
@buffer_view(scene, words)
@setup(fill_two)
@expects(vec4f(10.0, 2.0, 10.0, 2.0))
fn test_balls_beyond_the_count() -> vec4f {
    let point = vec3f(31.0, 0.0, 0.0);
    let ours = scene_nearest_3d(&scene, point, 0.0, surface_empty_3d(50.0));
    let loops = with_loop(point, 0.0, surface_empty_3d(50.0));
    return vec4f(ours.distance, ours.velocity.z, loops.distance, loops.velocity.z);
}

// An oversized count must still include the third ball and stop there. At the origin the
// first ball is nearest, with a gap of 9.
@buffer(words, 64u, 0u)
@buffer_view(scene, words)
@setup(fill_too_many)
@expects(vec4f(3.0, 1.0, 3.0, 1.0))
fn test_count_beyond_the_buffer() -> vec4f {
    let last = vec3f(30.0, 0.5, 0.0);
    let origin = vec3f(0.0);
    return vec4f(
        scene_nearest_3d(&scene, last, 0.0, surface_empty_3d(50.0)).velocity.z,
        scene_nearest_3d(&scene, origin, 0.0, surface_empty_3d(50.0)).velocity.z,
        with_loop(last, 0.0, surface_empty_3d(50.0)).velocity.z,
        with_loop(origin, 0.0, surface_empty_3d(50.0)).velocity.z,
    );
}

// At x = 15 both surfaces are 4 units away. The first ball wins their tie. A starting
// surface at distance 4 takes priority over both.
@buffer(words, 64u, 0u)
@buffer_view(scene, words)
@setup(fill_two)
@expects(vec4f(1.0, 9.0, 1.0, 9.0))
fn test_ties() -> vec4f {
    let point = vec3f(15.0, 0.0, 0.0);
    return vec4f(
        scene_nearest_3d(&scene, point, 0.0, surface_empty_3d(50.0)).velocity.z,
        scene_nearest_3d(&scene, point, 0.0, other(4.0)).velocity.z,
        with_loop(point, 0.0, surface_empty_3d(50.0)).velocity.z,
        with_loop(point, 0.0, other(4.0)).velocity.z,
    );
}

// Five seconds ago the second ball's centre was at the point, giving a distance of −1. It
// has moved 10 units along z, leaving a gap of 9.
@buffer(words, 64u, 0u)
@buffer_view(scene, words)
@setup(fill_two)
@expects(vec4f(9.0, -1.0, 9.0, -1.0))
fn test_earlier_in_the_frame() -> vec4f {
    let point = vec3f(20.0, 0.0, -10.0);
    return vec4f(
        scene_nearest_3d(&scene, point, 0.0, surface_empty_3d(50.0)).distance,
        scene_nearest_3d(&scene, point, 5.0, surface_empty_3d(50.0)).distance,
        with_loop(point, 0.0, surface_empty_3d(50.0)).distance,
        with_loop(point, 5.0, surface_empty_3d(50.0)).distance,
    );
}

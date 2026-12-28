// Ball i has radius 1 and sits at x = 10 * i, the centre of cell i. Its z velocity, i + 1,
// identifies it in lookup results. The 34 balls span two 32-bit words per cell.

import gale_gpu::collision::surface::surface_empty_3d;
import gale_gpu::host::scene::SceneSolids;
import gale_gpu::host::scene_grid::{
    SceneGrid,
    scene_grid_first_word,
    scene_grid_nearest_3d,
    scene_grid_outside,
    scene_grid_word
};

@group(1) @binding(0) var<storage, read_write> words: array<u32>;
@group(1) @binding(1) var<storage, read> scene: SceneSolids;
@group(1) @binding(2) var<storage, read_write> near_words: array<u32>;
@group(1) @binding(3) var<storage, read> near: array<u32>;

const balls = 34u;
const grid = SceneGrid(vec3f(-5.0), 10.0, vec3u(40u, 1u, 1u), 2u, 0.0, 0.0);

// Set up the lookup masks by hand. Mark balls 1 and 2 in cell 1, balls 31 and 32 in cell 16 and
// ball 33 in cell 33. Leave cell 3 empty.
fn fill(@builtin(local_invocation_index) lane: u32) {
    if lane != 0u {
        return;
    }
    words[0] = balls;
    for (var i = 0u; i < balls; i++) {
        let start = 4u + 20u * i;
        words[start] = bitcast<u32>(10.0 * f32(i));
        words[start + 3u] = bitcast<u32>(1.0);
        words[start + 7u] = bitcast<u32>(1.0);
        words[start + 14u] = bitcast<u32>(f32(i + 1u));
    }
    near_words[2] = 6u;
    near_words[32] = 1u << 31u;
    near_words[33] = 1u;
    near_words[67] = 2u;
}

// Half a cell's diagonal is 8.66 and the next ball starts 9 from the middle, so each cell notes
// only its own ball. Ball 3 is bit 3 of the first word. Ball 33 is bit 1 of the second. Cell 35
// lies beyond the last ball.
@buffer(words, 684u, 0u)
@buffer_view(scene, words)
@buffer(near_words, 80u, 0u)
@setup(fill)
@expects(vec4u(8u, 0u, 2u, 0u))
fn test_noted_balls() -> vec4u {
    return vec4u(
        scene_grid_word(&scene, grid, 6u),
        scene_grid_word(&scene, grid, 7u),
        scene_grid_word(&scene, grid, 67u),
        scene_grid_word(&scene, grid, 70u),
    );
}

// Far from the origin, positions round to multiples of 1/8192. Place one ball of radius 0.01 so
// that it only just overlaps the low corner of a grid at (1024, 1024, 1024). The gap to the corner
// is sqrt(3) * 0.0057373 = 0.0099373.
fn fill_far(@builtin(local_invocation_index) lane: u32) {
    if lane == 0u {
        words[0] = 1u;
        for (var axis = 0u; axis < 3u; axis++) {
            words[4u + axis] = bitcast<u32>(1023.9942626953125);
        }
        words[7] = bitcast<u32>(0.01);
        words[11] = bitcast<u32>(1.0);
    }
}

@buffer(words, 24u, 0u)
@buffer_view(scene, words)
@buffer(near_words, 80u, 0u)
@setup(fill_far)
@expects(1u)
fn test_rounding_far_away() -> u32 {
    return scene_grid_word(&scene, SceneGrid(vec3f(1024.0), 0.1, vec3u(4u), 1u, 0.0, 0.0), 0u);
}

// A tiny ball lies just left of the origin.
fn fill_tiny(@builtin(local_invocation_index) lane: u32) {
    if lane == 0u {
        words[0] = 1u;
        words[4] = bitcast<u32>(-0.00002);
        words[7] = bitcast<u32>(0.000001);
        words[11] = bitcast<u32>(1.0);
    }
}

// Seen from the corner at x = -1024, the ball's centre rounds to 0, where cell 8192 starts. That
// cell has to note the ball, although the ball lies in cell 8191.
@buffer(words, 24u, 0u)
@buffer_view(scene, words)
@buffer(near_words, 80u, 0u)
@setup(fill_tiny)
@expects(vec2u(8192u, 1u))
fn test_rounding_near_origin() -> vec2u {
    let long = SceneGrid(vec3f(-1024.0, 0.0, 0.0), 0.125, vec3u(8193u, 1u, 1u), 1u, 0.0, 0.0);
    return vec2u(scene_grid_first_word(long, vec3f(-0.00002, 0.0, 0.0)), scene_grid_word(&scene, long, 8192u));
}

// Adding 1 to the half diagonal reaches both neighbours, setting bits 2, 3 and 4. Ball 3 moves at 4
// units per second along z. Only a search covering the last five seconds should find it 20 units
// back along its path.
@buffer(words, 684u, 0u)
@buffer_view(scene, words)
@buffer(near_words, 80u, 0u)
@setup(fill)
@expects(vec3u(28u, 0u, 8u))
fn test_reach_and_time() -> vec3u {
    var wide = grid;
    wide.reach = 1.0;
    var below = grid;
    below.corner.z = -25.0;
    var earlier = below;
    earlier.seconds = 5.0;
    return vec3u(
        scene_grid_word(&scene, wide, 6u),
        scene_grid_word(&scene, below, 6u),
        scene_grid_word(&scene, earlier, 6u) & 8u,
    );
}

@expects(vec4u(0u, 66u, 0xffffffffu, 0xffffffffu))
fn test_first_word() -> vec4u {
    return vec4u(
        scene_grid_first_word(grid, vec3f(-4.9)),
        scene_grid_first_word(grid, vec3f(333.0, 0.0, 0.0)),
        scene_grid_first_word(grid, vec3f(395.0, 0.0, 0.0)),
        scene_grid_first_word(grid, vec3f(0.0, -5.1, 0.0)),
    );
}

// Cells run along x first, then y and z. Cell 1 + 4 * (2 + 3 * 3) = 45 starts at word 45 * 3 = 135.
@expects(135u)
fn test_first_word_in_three_dimensions() -> u32 {
    let block = SceneGrid(vec3f(0.0), 2.0, vec3u(4u, 3u, 5u), 3u, 0.0, 0.0);
    return scene_grid_first_word(block, vec3f(3.0, 5.0, 7.0));
}

// Ball 33 requires the second word. The deliberately empty mask for cell 3 should hide ball 3.
// Outside the grid, the lookup must search all balls.
@buffer(words, 684u, 0u)
@buffer_view(scene, words)
@buffer(near_words, 80u, 0u)
@buffer_view(near, near_words)
@setup(fill)
@expects(vec3f(34.0, 0.0, 6.0))
fn test_lookup() -> vec3f {
    let none = surface_empty_3d(50.0);
    return vec3f(
        scene_grid_nearest_3d(&scene, grid, &near, vec3f(331.0, 0.0, 0.0), 0.0, none).velocity.z,
        scene_grid_nearest_3d(&scene, grid, &near, vec3f(30.0, 0.0, 0.0), 0.0, none).velocity.z,
        scene_grid_nearest_3d(&scene, grid, &near, vec3f(50.0, 6.0, 0.0), 0.0, none).velocity.z,
    );
}

// With cells twice as large, the points halfway between balls 1 and 2 and between balls 31 and 32
// lie at the start of cells 1 and 16. Both balls are equally far, so the earlier one must win,
// even when they are in different words.
@buffer(words, 684u, 0u)
@buffer_view(scene, words)
@buffer(near_words, 80u, 0u)
@buffer_view(near, near_words)
@setup(fill)
@expects(vec2f(2.0, 32.0))
fn test_ties() -> vec2f {
    let none = surface_empty_3d(50.0);
    var large = grid;
    large.spacing = 20.0;
    return vec2f(
        scene_grid_nearest_3d(&scene, large, &near, vec3f(15.0, 0.0, 0.0), 0.0, none).velocity.z,
        scene_grid_nearest_3d(&scene, large, &near, vec3f(315.0, 0.0, 0.0), 0.0, none).velocity.z,
    );
}

// With one word per cell, the grid covers 32 balls. The lookup must still check balls 32 and 33.
@buffer(words, 684u, 0u)
@buffer_view(scene, words)
@buffer(near_words, 80u, 0u)
@buffer_view(near, near_words)
@setup(fill)
@expects(33.0)
fn test_more_shapes_than_bits() -> f32 {
    var small = grid;
    small.words = 1u;
    return scene_grid_nearest_3d(&scene, small, &near, vec3f(320.0, 2.0, 0.0), 0.0, surface_empty_3d(50.0)).velocity.z;
}

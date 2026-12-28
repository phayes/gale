import demo::ship_mist::{calm_density, even_mist, mist_corner, mist_span};

// The ship is at (10.3, 20.4) in the horizontal plane and points along +x. Moving 36 m
// back puts the grid centre at (-25.7, 20.4). Rounding to whole cells gives (-26, 20).
// Subtract half the 160 m width, or 80 m, from each coordinate to get (-106, -60).
// The grid starts at -1.5 m regardless of the ship's height.
@expects(vec3f(-106.0, -1.5, -60.0))
fn test_the_grid_leaves_room_for_the_wake() -> vec3f {
    return mist_corner(vec3f(10.3, 2.0, 20.4), vec2f(1.0, 0.0));
}

// The top of the mist is 5.76 m above the sea. A descending ray enters the mist after
// (15.76 - 5.76) / 0.1 = 100 units. A rising ray leaves it after (5.76 - 0.76) / 0.05 = 100
// units. A ray starting above the mist misses it if it rises or stops before reaching it.
@expects(vec4(true))
fn test_rays_meet_the_mist_near_the_sea() -> vec4<bool> {
    let falling = mist_span(15.76, -0.1, 250.0);
    let rising = mist_span(0.76, 0.05, 250.0);
    let away = mist_span(15.76, 0.1, 250.0);
    let short = mist_span(15.76, -0.1, 50.0);
    return vec4(
        distance(falling, vec2f(100.0, 250.0)) < 1e-2,
        distance(rising, vec2f(0.0, 100.0)) < 1e-2,
        away.x >= away.y,
        short.x >= short.y,
    );
}

// A level ray stays in the mist up to `stop` if it starts there, and misses it from above.
@expects(vec2(true))
fn test_level_rays_stay_at_their_height() -> vec2<bool> {
    let inside = mist_span(2.0, 0.0, 250.0);
    let above = mist_span(9.0, 0.0, 250.0);
    return vec2(all(inside == vec2f(0.0, 250.0)), above.x >= above.y);
}

// A drift of 30 m along x carries the patch at x = 20 m to x = 50 m, 30 m farther on.
// Without drift, the density at the second point should differ from the first.
@expects(vec2(true))
fn test_the_mist_drifts() -> vec2<bool> {
    let before = calm_density(vec3f(20.0, 1.0, 45.0), vec2f(0.0));
    let after = calm_density(vec3f(50.0, 1.0, 45.0), vec2f(30.0, 0.0));
    let still = calm_density(vec3f(50.0, 1.0, 45.0), vec2f(0.0));
    return vec2(abs(after - before) < 1e-5, abs(still - before) > 1e-3);
}

// From 100 m up, looking nearly straight down, the mist has a depth scale of 2.4 m.
// Integrating its density over height gives an optical depth of 0.45 * 2.4 * sqrt(pi) / 2
// ≈ 0.95713. The fraction of light that gets through is exp(-0.95713) ≈ 0.38399.
// Halving the density raises that fraction to sqrt(0.38399) ≈ 0.61967.
// Clear air lets all the light through and adds none.
@expects(vec3(true))
fn test_even_mist_hides_what_lies_behind() -> vec3<bool> {
    let eye = vec3f(0.0, 100.0, 0.0);
    let down = vec3f(0.001, -1.0, 0.0);
    return vec3(
        abs(even_mist(eye, down, 100.0, 1.0).a - 0.38399) < 0.003,
        abs(even_mist(eye, down, 100.0, 0.5).a - 0.61967) < 0.003,
        all(even_mist(eye, down, 100.0, 0.0) == vec4f(0.0, 0.0, 0.0, 1.0)),
    );
}

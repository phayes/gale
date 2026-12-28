import demo::ship_mist::{bank_depth, bank_span, even_mist, veil_depth};

// Looking level at height 0, each metre adds 0.0025 to the optical depth. Over 400 m the
// total is 1. At 28 m above the sea, the depth falls to exp(-1) = 0.367879 of that value.
// Halving the mist amount halves the depth.
@expects(vec3(true))
fn test_the_veil_thins_with_height() -> vec3<bool> {
    return vec3(
        abs(veil_depth(0.0, 0.0, 400.0, 1.0) - 1.0) < 1e-5,
        abs(veil_depth(28.0, 0.0, 400.0, 1.0) - 0.367879) < 1e-5,
        abs(veil_depth(0.0, 0.0, 400.0, 0.5) - 0.5) < 1e-5,
    );
}

// Looking straight up from sea level gives an optical depth of 0.0025 * 28 = 0.07.
// Looking down from 56 m excludes the fraction exp(-2) above the camera, leaving
// 0.07 * 0.864665 = 0.0605265. A nearly level view should agree with a level one.
@expects(vec3(true))
fn test_the_veil_adds_up_along_a_slope() -> vec3<bool> {
    return vec3(
        abs(veil_depth(0.0, 1.0, 3000.0, 1.0) - 0.07) < 1e-5,
        abs(veil_depth(56.0, -1.0, 56.0, 1.0) - 0.0605265) < 1e-5,
        abs(veil_depth(0.0, 1e-6, 400.0, 1.0) - 1.0) < 1e-4,
    );
}

// At full strength the bank depth is 8 m, so the cutoff is 2.4 * 8 = 19.2 m above the sea.
// Starting at 29.2 m and dropping 0.1 m per metre, the ray enters after 100 m.
// Starting at 9.2 m and rising 0.1 m per metre, it leaves after 100 m.
// A ray above the banks misses them if it points up or stops before reaching them.
@expects(vec4(true))
fn test_rays_meet_the_banks_near_the_sea() -> vec4<bool> {
    let falling = bank_span(29.2, -0.1, 250.0, 1.0);
    let rising = bank_span(9.2, 0.1, 250.0, 1.0);
    let away = bank_span(29.2, 0.1, 250.0, 1.0);
    let short = bank_span(29.2, -0.1, 50.0, 1.0);
    return vec4(
        distance(falling, vec2f(100.0, 250.0)) < 1e-2,
        distance(rising, vec2f(0.0, 100.0)) < 1e-2,
        away.x >= away.y,
        short.x >= short.y,
    );
}

// After the banks drift 30 m along x, the same patch should appear at the new position.
// Before the drift, that position should have a different density.
@expects(vec2(true))
fn test_the_banks_drift() -> vec2<bool> {
    let before = bank_depth(vec2f(20.0, 45.0), 1.0, vec2f(0.0), 1.0);
    let after = bank_depth(vec2f(50.0, 45.0), 1.0, vec2f(30.0, 0.0), 1.0);
    let still = bank_depth(vec2f(50.0, 45.0), 1.0, vec2f(0.0), 1.0);
    return vec2(abs(after - before) < 1e-6, abs(still - before) > 1e-4);
}

// Looking down from 100 m, the banks contribute about 0.03 * 8 * sqrt(pi) / 2 = 0.21269
// to the optical depth. The veil adds 0.07 * (1 - exp(-100 / 28)) = 0.06803.
// The fraction of light that gets through is exp(-0.28072) = 0.7552. Allow an error
// of 0.002 for the eight samples. Clear air passes all light and adds none.
@expects(vec2(true))
fn test_even_mist_hides_what_lies_behind() -> vec2<bool> {
    let eye = vec3f(0.0, 100.0, 0.0);
    let down = vec3f(0.001, -1.0, 0.0);
    return vec2(
        abs(even_mist(eye, down, 100.0, 1.0).a - 0.7552) < 0.002,
        all(even_mist(eye, down, 100.0, 0.0) == vec4f(0.0, 0.0, 0.0, 1.0)),
    );
}

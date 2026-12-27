import gale_physics::effects::mist::{MistLayer, mist_density, mist_refill};

// Use ground density 2, depth 0.5 and patch width 4. Set recovery to 0.5 per second.
fn layer(patchiness: f32) -> MistLayer {
    return MistLayer(2.0, 0.5, patchiness, 4.0, 0.5);
}

// In uniform mist, only height affects density. At and below ground it is 2. Heights
// 0.25, 0.5 and 1.5 are 0.5, 1 and 3 times the depth. This gives 2 × exp(-0.25) ≈
// 1.5576016, 2 × exp(-1) ≈ 0.7357589 and 2 × exp(-9) ≈ 0.000246820.
@expects(array(true, true, true, true, true))
fn test_even_layer_thins_with_height() -> array<bool, 5> {
    let even = layer(0.0);
    return array(
        mist_density(vec2f(0.0), 0.0, vec2f(0.0), even) == 2.0,
        mist_density(vec2f(9.1, 2.6), -3.0, vec2f(0.0), even) == 2.0,
        abs(mist_density(vec2f(1.3, -7.9), 0.25, vec2f(0.0), even) - 1.5576016) < 1e-5,
        abs(mist_density(vec2f(-42.1, 18.6), 0.5, vec2f(5.0, 3.0), even) - 0.7357589) < 1e-5,
        abs(mist_density(vec2f(6.4, 0.7), 1.5, vec2f(-2.0, 1.0), even) - 2.4682e-4) < 1e-7,
    );
}

// Take 4 samples per patch width on each axis across a square 32 patches wide. The mean
// should be within 0.1 of 2. Expect no negative samples, at least one nearly clear gap
// below 0.01 and a dense patch above 3.
@expects(vec4(true))
fn test_patches_vary_around_the_average() -> vec4<bool> {
    var sum = 0.0;
    var thinnest = 1e9;
    var thickest = 0.0;
    for (var i = 0u; i < 16384u; i++) {
        let place = vec2f(f32(i % 128u), f32(i / 128u)) + 0.5;
        let density = mist_density(place, 0.0, vec2f(0.0), layer(1.0));
        sum += density / 16384.0;
        thinnest = min(thinnest, density);
        thickest = max(thickest, density);
    }
    return vec4(abs(sum - 2.0) < 0.1, thinnest >= 0.0, (thinnest < 0.01), (thickest > 3.0));
}

// A drift of (3, -2) carries the sample at (1, 2.5) to (4, 0.5). Check that its density
// travels with it and changes at the original point.
@expects(vec2(true))
fn test_patches_follow_the_wind() -> vec2<bool> {
    let before = mist_density(vec2f(1.0, 2.5), 0.25, vec2f(0.0), layer(1.0));
    let after = mist_density(vec2f(4.0, 0.5), 0.25, vec2f(3.0, -2.0), layer(1.0));
    let here = mist_density(vec2f(1.0, 2.5), 0.25, vec2f(3.0, -2.0), layer(1.0));
    return vec2(abs(after - before) < 1e-5, abs(here - before) > 0.05);
}

// After 2 s at 0.5 per second, the difference from 3 shrinks by a factor of exp(-1).
// Starting at 0 gives 3 × (1 - exp(-1)) ≈ 1.8963617 in either one step or two equal
// steps. Starting at 5 gives 3 + 2 × exp(-1) ≈ 3.7357589. Starting at 3 leaves no
// difference.
@expects(vec4(true))
fn test_refill() -> vec4<bool> {
    let whole = mist_refill(0.0, 3.0, layer(0.0), 2.0);
    let halves = mist_refill(mist_refill(0.0, 3.0, layer(0.0), 1.0), 3.0, layer(0.0), 1.0);
    return vec4(
        abs(whole - 1.8963617) < 1e-5,
        abs(halves - 1.8963617) < 1e-5,
        abs(mist_refill(5.0, 3.0, layer(0.0), 2.0) - 3.7357589) < 1e-5,
        mist_refill(3.0, 3.0, layer(0.0), 2.0) == 3.0,
    );
}

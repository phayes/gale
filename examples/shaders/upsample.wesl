//! Enlarge a half-resolution image of smoke or mist while preserving object outlines.

/// Estimate of the smoke or mist visible at one full-resolution pixel.
public struct Enlarged {
    /// RGB stores light from the gas. Alpha is the fraction of background light that
    /// reaches the viewer, with 1 for clear air.
    colour: vec4f,
    /// If false, trace this pixel separately because nearby depths differ too much.
    is_matched: bool,
}

/// Returns a blend of the four nearby samples, favouring rays that ended close to the
/// target depth `stop`. Pass `pixel` in full-resolution pixel coordinates.
///
/// Use matching half-resolution textures for `colours` and `stops`. Store each ray's end
/// depth in the red channel of `stops`. Use positive depths in the same units. A depth
/// matches if it differs from `stop` by less than 5%.
@must_use
public fn enlarge(colours: texture_2d<f32>, stops: texture_2d<f32>, pixel: vec2f, stop: f32) -> Enlarged {
    let place = pixel * 0.5 - 0.5;
    let share = fract(place);
    let last = vec2i(textureDimensions(colours)) - 1;
    var sum = vec4f(0.0);
    var total = 0.0;
    var is_matched = false;
    for (var i = 0u; i < 4u; i++) {
        let corner = vec2u(i & 1u, i >> 1u);
        let block = clamp(vec2i(floor(place)) + vec2i(corner), vec2i(0), last);
        let sides = mix(1.0 - share, share, vec2f(corner));
        let apart = abs(textureLoad(stops, block, 0).x - stop) + 0.01 * stop;
        let weight = (sides.x * sides.y + 1e-3) / (apart * apart);
        sum += weight * textureLoad(colours, block, 0);
        total += weight;
        is_matched |= apart < 0.06 * stop;
    }
    return Enlarged(sum / total, is_matched);
}

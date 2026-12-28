import demo::fire_scene::{FireSettings, Lamp, burn_cell, ground_place, ground_uv, lamp_light};
import demo::smoke_scene::SmokeStep;
import gale_gpu::effects::fire::FireMaterial;
import gale_gpu::solvers::gas::GasMaterial;

@group(1) @binding(0) var gas_out: texture_storage_3d<rgba16float, write>;
@group(1) @binding(1) var gas: texture_3d<f32>;

// Each cell is 1 m wide. The grid starts at (0, -0.5, 0), 0.5 m below ground, so the
// first inner row clears the ground. The ball has radius 1 m and sits at (4.5, 3, 2.5),
// the centre of cell (4, 3, 2). In 0.5 s, half the fuel with enough oxygen burns. Each
// unit burned adds 1200 K. The gas never cools and the smoke never fades.
fn settings(puff_radius: f32) -> FireSettings {
    let material = GasMaterial(300.0, 9.8, 0.0, 0.0, 0.0, 0.0, 0.0);
    let ball = vec3f(4.5, 3.0, 2.5);
    let air = SmokeStep(
        ball, 1.0, vec3f(0.0), 0.5, vec3f(0.0, -0.5, 0.0), 1.0, vec3f(0.0), 0.0, vec3f(0.0), 0.0, 0.0, 300.0, material,
    );
    let fire = FireMaterial(500.0, 1.3862944, 1200.0, 4.0, 0.0);
    return FireSettings(air, vec3f(2.5, 4.0, 4.5), puff_radius, 3.0, 0.25, fire);
}

// A point 6 m along either ground axis maps halfway from the texture centre to the edge.
//
// A lamp 3 m overhead with a reach of 4 m has an effective distance of sqrt(3² + 4²) = 5 m. The
// light on the ground is 10 × (3 / 5) / 25 = 0.24.
@expects(vec3(true))
fn test_ground_light() -> vec3<bool> {
    let lamp = Lamp(vec3f(1.0, 3.0, 2.0), 4.0, vec3f(10.0, 0.0, 5.0));
    let lit = lamp_light(lamp, vec3f(1.0, 0.0, 2.0), vec3f(0.0, 1.0, 0.0));
    return vec3(
        all(abs(ground_uv(vec2f(6.0, -6.0)) - vec2f(0.75, 0.25)) < vec2f(1e-6)),
        all(abs(ground_place(vec2f(0.75, 0.25)) - vec2f(6.0, -6.0)) < vec2f(1e-5)),
        all(abs(lit - vec3f(0.24, 0.0, 0.12)) < vec3f(1e-6)),
    );
}

// Start each cell with fresh air and one unit of fuel at 300 + 300 = 600 K.
fn fill(@builtin(workgroup_id) cell: vec3u) {
    textureStore(gas_out, cell, vec4f(0.0, 300.0, 1.0, 0.0));
}

fn clear(@builtin(workgroup_id) cell: vec3u) {
    textureStore(gas_out, cell, vec4f(0.0));
}

// In open air, 0.5 units of fuel burn and add 0.5 × 1200 = 600 K. The temperature rises
// from 600 K to 1200 K, or 900 K above ambient. The volume doubles, so the expansion rate
// is ln(2) / 0.5 ≈ 1.3863 per second. Soot density would be 0.5 × 4 = 2 at 300 K.
// At 1200 K it is 2 × 300 / 1200 = 0.5. The ball's centre and the outside layer hold
// no gas and have zero expansion.
@texture(gas_out, rgba16float, 8, 8, 8)
@texture_view(gas, gas_out)
@setup(fill, 8, 8, 8)
@expects(vec4(true))
fn test_fuel_burns_only_in_open_cells() -> vec4<bool> {
    let open = burn_cell(settings(0.0), gas, vec3u(1, 4, 4));
    let solid = burn_cell(settings(0.0), gas, vec3u(4, 3, 2));
    let outside = burn_cell(settings(0.0), gas, vec3u(6, 3, 3));
    return vec4(
        all(abs(open.gas - vec4f(0.5, 900.0, 0.5, 0.5)) < vec4f(1e-3, 0.5, 1e-3, 1e-3)),
        abs(open.expansion - 1.3862944) < 1e-3,
        all(solid.gas == vec4f(0.0)) && solid.expansion == 0.0,
        all(outside.gas == vec4f(0.0)) && outside.expansion == 0.0,
    );
}

// The ball's surface passes through the centre of cell (3, 3, 2). Half the cell is open,
// so each gas value and the expansion rate are half those in open air.
@texture(gas_out, rgba16float, 8, 8, 8)
@texture_view(gas, gas_out)
@setup(fill, 8, 8, 8)
@expects(vec2(true))
fn test_a_half_open_cell_holds_half_the_fire() -> vec2<bool> {
    let half = burn_cell(settings(0.0), gas, vec3u(3, 3, 2));
    return vec2(
        all(abs(half.gas - vec4f(0.25, 450.0, 0.25, 0.25)) < vec4f(1e-3, 0.5, 1e-3, 1e-3)),
        abs(half.expansion - 0.6931472) < 1e-3,
    );
}

// With a radius of 1 m, the fireball fills only about half its centre cell. The fuel
// still starts at 300 + 300 = 600 K, above the 500 K ignition point. Burning raises the
// temperature further.
@texture(gas_out, rgba16float, 8, 8, 8)
@texture_view(gas, gas_out)
@setup(clear, 8, 8, 8)
@expects(vec2(true))
fn test_a_small_fire_can_start() -> vec2<bool> {
    let small = burn_cell(settings(1.0), gas, vec3u(2, 4, 4)).gas;
    return vec2(small.y > 310.0, small.z > 0.1);
}

// At radius 4 m, the fireball fills its centre cell with 3 units of fuel at 600 K. With
// 0.25 of the oxygen already used, 0.75 remains. Half of that lets 0.375 units of fuel
// burn, adding 0.375 × 1200 = 450 K. Heating reaches 300 + 450 = 750 K, fuel falls to
// 2.625 and the fraction of oxygen used rises to 0.625. Without a fireball the air stays
// clean.
@texture(gas_out, rgba16float, 8, 8, 8)
@texture_view(gas, gas_out)
@setup(clear, 8, 8, 8)
@expects(vec2(true))
fn test_a_fireball_starts_in_clean_air() -> vec2<bool> {
    let started = burn_cell(settings(4.0), gas, vec3u(2, 4, 4)).gas;
    let clean = burn_cell(settings(0.0), gas, vec3u(2, 4, 4));
    return vec2(
        all(abs(started.yzw - vec3f(750.0, 2.625, 0.625)) < vec3f(0.5, 1e-3, 1e-3)),
        all(clean.gas == vec4f(0.0)) && clean.expansion == 0.0,
    );
}

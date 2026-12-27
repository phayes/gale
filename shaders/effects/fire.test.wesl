import gale_physics::effects::fire::{FireMaterial, FireStep, fire_step};

// With no cooling and a burn rate of 2 × ln 2 per second, the fraction of burnable fuel
// left after 0.5 s is exp(-2 × ln 2 × 0.5) = 0.5.
const half_burnt = FireMaterial(500.0, 1.3862944, 1200.0, 4.0, 0.0);

// The gas starts at 300 + 300 = 600 K. Burning 0.5 units adds 0.5 × 1200 = 600 K.
// That leaves 0.5 units of fuel and uses half the oxygen. At 1200 K the gas is 900 K
// above ambient and occupies twice its original volume. The log of the volume ratio is
// ln 2 ≈ 0.6931, so the expansion rate is ln 2 / 0.5 ≈ 1.3863 per second.
//
// Doubling the volume drops the original smoke density from 2 to 1. The new soot has
// density 0.5 × 4 = 2 at 300 K. At 1200 K it contributes 2 × 300 / 1200 = 0.5,
// bringing the total density to 1.5.
@expects(vec2(true))
fn test_fire_heats_swells_and_smokes() -> vec2<bool> {
    let step = fire_step(vec4f(2.0, 300.0, 1.0, 0.0), 300.0, half_burnt, 0.5);
    return vec2(
        all(abs(step.gas - vec4f(1.5, 900.0, 0.5, 0.5)) < vec4f(1e-3, 0.1, 1e-4, 1e-4)),
        abs(step.expansion - 1.3862944) < 1e-3,
    );
}

// The first cell has enough oxygen for 1 - 0.75 = 0.25 units of fuel. It runs out of
// oxygen with 3 - 0.25 = 2.75 units left. The second cell burns all 0.25 units of fuel
// and uses a quarter of its oxygen. Both gain 0.25 × 1200 = 300 K, bringing heating to 600 K.
@expects(vec2(true))
fn test_fire_stops_without_oxygen_or_fuel() -> vec2<bool> {
    let rich = fire_step(vec4f(0.0, 300.0, 3.0, 0.75), 300.0, half_burnt, 60.0).gas;
    let lean = fire_step(vec4f(0.0, 300.0, 0.25, 0.0), 300.0, half_burnt, 60.0).gas;
    return vec2(
        all(abs(rich.yzw - vec3f(600.0, 2.75, 1.0)) < vec3f(0.1, 1e-4, 1e-4)),
        all(abs(lean.yzw - vec3f(600.0, 0.0, 0.25)) < vec3f(0.1, 1e-4, 1e-4)),
    );
}

// At the ignition temperature of 300 + 200 = 500 K, the full unit of fuel remains.
// At 501 K the fire starts and half a unit remains after 0.5 s.
@expects(vec2f(1.0, 0.5))
fn test_fire_needs_heat_to_start() -> vec2f {
    let cold = fire_step(vec4f(0.0, 200.0, 1.0, 0.0), 300.0, half_burnt, 0.5).gas.z;
    let hot = fire_step(vec4f(0.0, 201.0, 1.0, 0.0), 300.0, half_burnt, 0.5).gas.z;
    return round(1000.0 * vec2f(cold, hot)) / 1000.0;
}

// Over 1000 s the gas burns the full unit of fuel, uses all the oxygen and cools back to 300 K.
// It started at 600 K, so its volume halves. The expansion rate times 1000 s is
// ln(300 / 600) = -ln 2 ≈ -0.6931. The original smoke density doubles from 2 to 4.
// At 300 K the new soot adds another 4, giving 8 in total.
@expects(vec2(true))
fn test_fire_loses_the_heat_it_makes() -> vec2<bool> {
    let step = fire_step(vec4f(2.0, 300.0, 1.0, 0.0), 300.0, FireMaterial(500.0, 1.0, 1200.0, 4.0, 1.0), 1000.0);
    return vec2(
        all(abs(step.gas - vec4f(8.0, 0.0, 0.0, 1.0)) < vec4f(1e-3, 1e-3, 1e-4, 1e-4)),
        abs(1000.0 * step.expansion + 0.6931) < 1e-3,
    );
}

// With the surrounding air at just 1 K, its radiation is negligible. For cooling rate r,
// the gas temperature T in kelvin follows dT/dt ≈ -1000 r (T / 1000)^4. Integrating from
// 1500 K to 750 K gives r t ≈ (0.75^-3 - 1.5^-3) / 3 ≈ 0.691358. Use that rate for 1 s
// in 400 short steps. The final heating should be about 750 - 1 = 749 K.
//
// Halving the temperature halves the volume and doubles the smoke density from 1 to 2.
// Adding up the expansion rate times each step's duration gives ln(1/2) ≈ -0.6931.
@expects(vec3(true))
fn test_fire_shrinks_as_it_cools() -> vec3<bool> {
    let cooling = FireMaterial(500.0, 1.0, 1200.0, 4.0, 0.691358);
    const steps = 400u;
    var gas = vec4f(1.0, 1499.0, 0.0, 0.0);
    var swelling = 0.0;
    for (var i = 0u; i < steps; i++) {
        let step = fire_step(gas, 1.0, cooling, 1.0 / f32(steps));
        gas = step.gas;
        swelling += step.expansion / f32(steps);
    }
    return vec3(abs(gas.y - 749.0) < 3.0, abs(gas.x - 2.0) < 0.01, abs(swelling + 0.6931) < 0.005);
}

// Even above ignition with oxygen available, a zero-length step leaves all four gas
// values unchanged and gives zero expansion.
@expects(vec2(true))
fn test_fire_stands_still_without_time() -> vec2<bool> {
    let step = fire_step(vec4f(2.0, 900.0, 1.0, 0.25), 300.0, half_burnt, 0.0);
    return vec2(all(step.gas == vec4f(2.0, 900.0, 1.0, 0.25)), step.expansion == 0.0);
}

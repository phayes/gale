// Update the gas in each cell and save its expansion rate for the pressure calculation.

import gale_physics::effects::fire::{FireMaterial, fire_step};

struct Burn {
    // Surrounding air temperature in kelvin. Add it to the cell's heating to get its temperature.
    ambient: f32,
    dt: f32,
    @align(16) fire: FireMaterial,
}

@group(0) @binding(0) var<uniform> burn: Burn;
@group(0) @binding(1) var<storage, read_write> cells: array<vec4f>;
// Before adjusting pressure, subtract each cell's expansion rate from its net outflow.
@group(0) @binding(2) var<storage, read_write> expansion: array<f32>;

@compute @workgroup_size(64)
fn burn_cells(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= min(arrayLength(&cells), arrayLength(&expansion)) {
        return;
    }
    let step = fire_step(cells[id.x], burn.ambient, burn.fire, burn.dt);
    cells[id.x] = step.gas;
    expansion[id.x] = step.expansion;
}

//! Build the WebGPU shaders and pipeline settings for the demo and benchmark pages.
//!
//! Run `cargo run --example link_demo` from the repository root, then serve `demo/`
//! with a static file server.

use std::{error::Error, fs, path::Path};

use workgroup::config::WorkgroupConfig;

// Build one shader per name for the demos and benchmarks. The gas simulations share
// `gas_passes` to measure airflow and adjust air speeds, `gas_balance` to find pressure,
// and `bake_curls` for fine detail. Browsers that cannot run `gas_balance` use the
// deprecated `gas_balance_slow`.
const SHADERS: [&str; 67] = [
    "meadow",
    "grass",
    "step_campfire",
    "leaves",
    "embers",
    "smoke_trail",
    "rain",
    "hair",
    "ferns",
    "tree",
    "swing",
    "flag",
    "pond",
    "snow",
    "bake_rock",
    "bake_wind",
    "draw",
    "volume",
    "benchmark_water",
    "benchmark_ground",
    "benchmark_tiles",
    "benchmark_ropes",
    "benchmark_sheets",
    "ocean_waves",
    "ocean_shrink",
    "ocean_float",
    "ocean_camera",
    "ocean_foam",
    "ocean_draw",
    "ocean_objects",
    "ship_textures",
    "ship_float",
    "ship_sails",
    "ship_press",
    "ship_rig",
    "ship_ropes",
    "ship_foam",
    "ship_sea",
    "ship_mesh",
    "ship_cloth",
    "ship_lines",
    "ship_smoke_step",
    "ship_smoke_light",
    "ship_smoke_draw",
    "ship_mist_step",
    "ship_mist_draw",
    "gas_passes",
    "gas_balance",
    "gas_balance_slow",
    "bake_curls",
    "smoke_step",
    "smoke_light",
    "smoke_draw",
    "fire_step",
    "fire_light",
    "fire_draw",
    "mist_step",
    "mist_light",
    "mist_draw",
    "soft_step",
    "soft_draw",
    "tumble_near",
    "tumble_grass",
    "tumble_leaves",
    "tumble_smoke_step",
    "tumble_smoke_draw",
    "tumble_draw",
];

// Build a second version of each listed shader as `<name>_own_loop`. It loops over shapes
// directly so browsers can use it without support for storage buffer pointer parameters.
const OWN_LOOP: [&str; 4] = [
    "tumble_grass",
    "tumble_leaves",
    "tumble_smoke_step",
    "tumble_draw",
];

// Each entry gives a configuration name, the number of invocations per workgroup and
// the shared memory per workgroup in 32-bit words.
//
// Reserve 7 words per tree point, 3 per rope point and 6 per flag point. Use one extra
// word per 32 flag points to mark which points stay pinned to the pole.
// Use at least 128 invocations so each handles at most 4 flag points. Nibe's
// Fourier transform uses 4 words per invocation.
//
// The largest sail uses 506 of 512 points. Reserve 3 words for the force at each of its 45
// attachments. Rigging needs 17 words for each of the 26 spars.
//
// For each soft object, 128 invocations share up to 1024 points. Reserve 4 words of shared
// memory per invocation for its work on up to 8 points.
//
// Use `gas_gather` for `gather_error`. Each of the 64 fine cells contributes 4 words.
// For the other passes, `gas_balance` reserves 1000 words for an 8 × 8 × 8 block and its
// neighbours, plus 64 words for the coarse pressure correction.
const WORKGROUPS: [(&str, u32, u32); 12] = [
    ("benchmark_ropes", 32, 3 * 32),
    ("benchmark_sheets", 128, 6 * 512 + 16),
    ("tree", 64, 7 * 64),
    ("swing", 32, 3 * 32),
    ("flag", 128, 6 * 512 + 16),
    ("ocean_waves", 64, 4 * 64),
    ("ship_sails", 128, 7 * 512 + 2 * 16 + 3 * 45 + 1),
    ("ship_press", 256, 4 * 256),
    ("ship_rig", 64, 17 * 26 + 4 * 64),
    ("soft_step", 128, 4 * 128),
    ("gas_balance", 256, 1000 + 64),
    ("gas_gather", 64, 4 * 64),
];

// Resolve imports from the example directory and Gale's packages. Write one WGSL
// file per entry module to `demo/generated/`, replacing any previous version.
fn main() -> Result<(), Box<dyn Error>> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let out = root.join("demo/generated");
    fs::create_dir_all(&out)?;

    let builds = SHADERS.map(|name| (name, name.to_string(), false));
    let own_loop = OWN_LOOP.map(|name| (name, format!("{name}_own_loop"), true));
    for (name, output, has_own_loop) in builds.into_iter().chain(own_loop) {
        let mut resolver = wesl::resolver::StandardResolver::new(root.join("examples/shaders"));
        for package in gale_gpu::shader_packages() {
            resolver.add_package(package);
        }
        let mut options = wesl::CompileOptions::default();
        options.features.set("own_loop", has_own_loop);
        let wgsl = wesl::Compiler::new(options)
            .with_resolver(resolver)
            .compile_module(&format!("package::{name}").parse()?)?
            .to_string();
        let path = out.join(output).with_extension("wgsl");
        fs::write(&path, wgsl)?;
        println!("Wrote {}", path.display());
    }

    let path = out.join("constants.json");
    fs::write(&path, pipeline_constants()?)?;
    println!("Wrote {}", path.display());
    Ok(())
}

// Return the pipeline constants for each effect in `WORKGROUPS` as JSON. WebGPU needs
// the names the linker gives these constants in the generated WGSL.
fn pipeline_constants() -> Result<String, Box<dyn Error>> {
    let mut effects = Vec::new();
    for (effect, size, words) in WORKGROUPS {
        let constants: Vec<_> = WorkgroupConfig::linear(size)
            .with_scratch_words(words)
            .pipeline_constants(&wesl::mangler::EscapeMangler)?
            .into_iter()
            .map(|(name, value)| format!("\"{name}\": {value}"))
            .collect();
        effects.push(format!("  \"{effect}\": {{ {} }}", constants.join(", ")));
    }
    Ok(format!("{{\n{}\n}}\n", effects.join(",\n")))
}

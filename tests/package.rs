//! Check that a Rust application can register Gale's dependencies, link shaders and
//! validate the resulting WGSL.

use std::{
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
};
use wesl::syntax::{Function, GlobalDeclaration, TranslationUnit, Visibility};

fn root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

/// Returns sorted paths to all WESL files under `dir`, including subdirectories and
/// excluding `.test.wesl` files.
fn shaders(dir: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy();
        if path.is_dir() {
            found.extend(shaders(&path));
        } else if name.ends_with(".wesl") && !name.ends_with(".test.wesl") {
            found.push(path);
        }
    }
    found.sort();
    found
}

/// Returns the path and parsed source of every module in the library.
fn library() -> impl Iterator<Item = (PathBuf, TranslationUnit)> {
    shaders(&root().join("shaders")).into_iter().map(|file| {
        let module = fs::read_to_string(&file).unwrap().parse().unwrap();
        (file, module)
    })
}

/// Returns the functions that other packages can import from `module`.
fn public_functions(module: &TranslationUnit) -> impl Iterator<Item = &Function> {
    module
        .global_declarations
        .iter()
        .filter_map(|declaration| match declaration.node() {
            GlobalDeclaration::Function(function) => Some(function),
            _ => None,
        })
        .filter(|function| function.visibility == Visibility::Public)
}

/// Compiles module `name` in `dir` to WGSL with the same package registrations
/// an application uses.
fn compile(dir: &Path, name: &str) -> String {
    let mut resolver = wesl::resolver::StandardResolver::new(dir);
    for package in gale_gpu::shader_packages() {
        resolver.add_package(package);
    }
    wesl::Compiler::default()
        .with_resolver(resolver)
        .compile_module(&format!("package::{name}").parse().unwrap())
        .unwrap_or_else(|error| panic!("{name}: {error}"))
        .to_string()
}

/// Validates WGSL with optional capabilities disabled to catch accidental dependencies on
/// extra device features.
fn validate(name: &str, wgsl: &str) -> (naga::Module, naga::valid::ModuleInfo) {
    let module = naga::front::wgsl::parse_str(wgsl)
        .unwrap_or_else(|error| panic!("{name}: {}", error.emit_to_string(wgsl)));
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap_or_else(|error| panic!("{name}: {error:?}"));
    (module, info)
}

#[test]
fn dependencies_are_shared_with_nibe() {
    let ours = gale_gpu::gale_gpu::PACKAGE.dependencies;
    let mut names: Vec<_> = ours.iter().map(|package| package.root.name).collect();
    names.sort_unstable();
    assert_eq!(names, ["nibe_gpu", "workgroup"]);

    // Both packages must reference the same `workgroup` instance so a shader has a
    // single workgroup size configuration.
    for package in [&gale_gpu::gale_gpu::PACKAGE, &nibe_gpu::nibe_gpu::PACKAGE] {
        assert!(
            package
                .dependencies
                .iter()
                .any(|dependency| std::ptr::eq(*dependency, &workgroup::workgroup::PACKAGE))
        );
    }
}

#[test]
fn application_shaders_validate_without_extra_capabilities() {
    for dir in ["tests/shaders", "examples/shaders"] {
        let dir = root().join(dir);
        let files = shaders(&dir);
        assert!(!files.is_empty(), "no shaders in {}", dir.display());

        for file in files {
            let name = file.file_stem().unwrap().to_str().unwrap();
            validate(name, &compile(&dir, name));
        }
    }
}

/// Returns the workgroup memory in bytes that WebGPU counts for shader `name`
/// with `lanes` invocations and `words` words of shared scratch memory.
fn workgroup_bytes(name: &str, lanes: u32, words: u32) -> u32 {
    let wgsl = compile(&root().join("tests/shaders"), name);
    let (module, info) = validate(name, &wgsl);

    // Fix the sizes as an application does when it creates a pipeline.
    let constants = workgroup::config::WorkgroupConfig::linear(lanes)
        .with_scratch_words(words)
        .pipeline_constants(&wesl::mangler::EscapeMangler)
        .unwrap()
        .into_iter()
        .collect();
    let (pipeline, _) = naga::back::pipeline_constants::process_overrides(
        &module,
        &info,
        Some((naga::ShaderStage::Compute, "main")),
        &constants,
    )
    .unwrap();

    // Each variable's size is rounded up to 16 bytes.
    let mut layouts = naga::proc::Layouter::default();
    layouts.update(pipeline.to_ctx()).unwrap();
    pipeline
        .global_variables
        .iter()
        .filter(|(_, variable)| variable.space == naga::AddressSpace::WorkGroup)
        .map(|(_, variable)| layouts[variable.ty].size.next_multiple_of(16))
        .sum()
}

#[test]
fn effects_use_the_documented_workgroup_memory() {
    // WebGPU rounds the scratch array up to 16-byte blocks. The allocator adds
    // 32 bytes. Any excess means the shader uses extra workgroup memory. Shader
    // tests check that 3 words per rope point, 7 per tree point and 4 per soft
    // body invocation suffice.
    for (name, words) in [("rope", 3), ("rigged_tree", 7), ("soft_body", 4)] {
        for lanes in [7, 64, 256] {
            assert_eq!(
                workgroup_bytes(name, lanes, words * lanes),
                (words * lanes * 4).next_multiple_of(16) + 32,
                "{name} with {lanes} lanes"
            );
        }
    }

    // At 677 points, cloth needs 6 words per point and 22 words for pins.
    // Including the allocator leaves 16 of WebGPU's guaranteed 16384 bytes. One
    // more point needs 24 bytes, so 677 is the largest sheet that fits.
    assert_eq!(
        workgroup_bytes("cloth", 256, 6 * 677 + 22),
        (6 * 677 + 22) * 4 + 32
    );

    // The full ship's 27 bodies use 17 scratch words each. Summing the loads needs another 4
    // words per invocation.
    let words = 17 * 27 + 4 * 64;
    assert_eq!(
        workgroup_bytes("rigging", 64, words),
        (words * 4).next_multiple_of(16) + 32
    );
}

#[test]
fn building_blocks_do_not_depend_on_effects_or_scratch_memory() {
    let library = root().join("shaders");
    let effects = library.join("effects");
    let (effects, blocks): (Vec<_>, Vec<_>) = shaders(&library)
        .into_iter()
        .partition(|file| file.starts_with(&effects));
    assert!(!effects.is_empty() && !blocks.is_empty());

    for file in blocks {
        // Printing the parsed module removes comments that might mention
        // effects and makes the spacing in import paths consistent.
        let source = fs::read_to_string(&file).unwrap();
        let module: wesl::syntax::TranslationUnit = source.parse().unwrap();
        let imports: String = module.imports.iter().map(ToString::to_string).collect();
        let code = module.to_string();
        for name in ["effects", "scratch"] {
            // An import can rename a module, so look for its name anywhere in the imports.
            assert!(
                !imports.contains(name) && !code.contains(&format!("{name}::")),
                "{} uses {name}",
                file.display()
            );
        }
    }
}

#[test]
fn public_functions_have_a_consumer() {
    // The linker removes unused functions. Require a call in a test shader so each
    // public function reaches validation.
    let mut called = BTreeSet::new();
    for file in shaders(&root().join("tests/shaders")) {
        // Count names immediately followed by `(`. This skips imports but assumes calls
        // have no intervening space and comments contain no call examples.
        let source = fs::read_to_string(file).unwrap();
        for (end, _) in source.match_indices('(') {
            let name = source[..end]
                .rsplit(|c: char| !c.is_alphanumeric() && c != '_')
                .next()
                .unwrap();
            called.insert(name.to_owned());
        }
    }

    let mut checked = 0;
    for (_, module) in library() {
        for function in public_functions(&module) {
            let name = function.ident.to_string();
            assert!(
                called.contains(&name),
                "no shader in tests/shaders calls {name}"
            );
            checked += 1;
        }
    }
    assert!(checked > 0, "found no public functions");
}

#[test]
fn only_host_functions_take_pointers() {
    // Applications with their own buffers use everything outside `host`, so those functions
    // take plain values. A host function may read an application's storage buffer.
    let host = root().join("shaders/host");
    let mut host_pointers = 0;
    for (file, module) in library() {
        for function in public_functions(&module) {
            for parameter in &function.parameters {
                let ty = parameter.ty.to_string().replace(' ', "");
                if !ty.starts_with("ptr") {
                    continue;
                }
                let name = &function.ident;
                assert!(file.starts_with(&host), "{name} takes a pointer: {ty}");
                assert!(
                    ty.starts_with("ptr<storage,") && !ty.contains("write"),
                    "{name} must take a read-only storage pointer: {ty}"
                );
                host_pointers += 1;
            }
        }
    }
    assert!(host_pointers > 0, "found no pointers in host functions");
}

#[test]
fn the_library_leaves_resources_to_the_application() {
    for (file, module) in library() {
        for declaration in &module.global_declarations {
            if let GlobalDeclaration::Declaration(variable) = declaration.node() {
                assert!(
                    !variable.kind.is_var(),
                    "{} declares {}",
                    file.display(),
                    variable.ident
                );
            }
        }
    }
}

#[test]
fn only_host_modules_depend_on_the_host() {
    let host = root().join("shaders/host");
    for (file, module) in library() {
        if file.starts_with(&host) {
            continue;
        }

        // Printing the parsed module removes comments that might mention the host.
        let imports: String = module.imports.iter().map(ToString::to_string).collect();
        assert!(
            !imports.contains("host::") && !module.to_string().contains("host::"),
            "{} uses a host module",
            file.display()
        );
    }
}

#[test]
fn value_functions_work_with_released_wgpu() {
    // The fork of naga accepts more than released versions do. These shaders use the shape
    // list and an application's own buffer without passing pointers.
    let dir = root().join("tests/shaders");
    for name in ["solid", "scene_portable"] {
        let wgsl = compile(&dir, name);
        let module = naga_released::front::wgsl::parse_str(&wgsl)
            .unwrap_or_else(|error| panic!("{name}: {}", error.emit_to_string(&wgsl)));
        naga_released::valid::Validator::new(
            naga_released::valid::ValidationFlags::all(),
            naga_released::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap_or_else(|error| panic!("{name}: {error:?}"));
    }
}

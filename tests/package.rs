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

/// Returns the functions in `module` that other packages can import.
fn public_functions(module: &TranslationUnit) -> impl Iterator<Item = &Function> {
    functions(module).filter(|function| function.visibility == Visibility::Public)
}

/// Returns all functions declared in `module`, including private ones.
fn functions(module: &TranslationUnit) -> impl Iterator<Item = &Function> {
    module
        .global_declarations
        .iter()
        .filter_map(|declaration| match declaration.node() {
            GlobalDeclaration::Function(function) => Some(function),
            _ => None,
        })
}

/// Compiles module `name` in `dir` to WGSL with the same package registrations
/// an application uses.
fn compile(dir: &Path, name: &str) -> String {
    compile_with(dir, name, &[])
}

/// Compiles a module like [`compile`] with the WESL flags listed in `features` enabled.
fn compile_with(dir: &Path, name: &str, features: &[&str]) -> String {
    let mut resolver = wesl::resolver::StandardResolver::new(dir);
    for package in gale_gpu::shader_packages() {
        resolver.add_package(package);
    }
    let mut options = wesl::CompileOptions::default();
    for feature in features {
        options.features.set(feature, true);
    }
    wesl::Compiler::new(options)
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

#[test]
fn shapes_have_the_same_layout_in_rust_and_wesl() {
    use gale_host::{SceneSolids, Solid3d};
    use std::mem::offset_of;

    let wgsl = compile(&root().join("tests/shaders"), "host_scene");
    let (module, _) = validate("host_scene", &wgsl);

    // The linker prefixes each name with its module path. Match the suffix to find the
    // struct, then read its byte size and each field's name, WGSL type and byte offset.
    let layout = |ending: &str| {
        let (_, ty) = module
            .types
            .iter()
            .find(|(_, ty)| ty.name.as_ref().is_some_and(|name| name.ends_with(ending)))
            .unwrap_or_else(|| panic!("found no struct {ending}"));
        let naga::TypeInner::Struct { members, span } = &ty.inner else {
            panic!("{ending} is not a struct");
        };
        let fields: Vec<_> = members
            .iter()
            .map(|member| {
                let ty = match module.types[member.ty].inner {
                    naga::TypeInner::Scalar(naga::Scalar::F32) => "f32",
                    naga::TypeInner::Scalar(naga::Scalar::U32) => "u32",
                    naga::TypeInner::Vector { size, scalar } if scalar == naga::Scalar::F32 => {
                        ["vec2f", "vec3f", "vec4f"][size as usize - 2]
                    }
                    naga::TypeInner::Array { .. } => "array",
                    ref other => panic!("unexpected field type {other:?}"),
                };
                (member.name.clone().unwrap(), ty, member.offset as usize)
            })
            .collect();
        (fields, *span as usize)
    };

    // Check both layouts against the byte offsets that callers in other languages use.
    let (fields, size) = layout("Solid_3d");
    let expected = [
        ("position", "vec3f", 0, offset_of!(Solid3d, position)),
        ("radius", "f32", 12, offset_of!(Solid3d, radius)),
        ("orientation", "vec4f", 16, offset_of!(Solid3d, orientation)),
        ("half_size", "vec3f", 32, offset_of!(Solid3d, half_size)),
        ("velocity", "vec3f", 48, offset_of!(Solid3d, velocity)),
        ("spin", "vec3f", 64, offset_of!(Solid3d, spin)),
    ];
    assert_eq!(fields.len(), expected.len());
    for ((name, ty, offset), (rust_name, rust_ty, documented, rust_offset)) in
        fields.iter().zip(expected)
    {
        assert_eq!((name.as_str(), *ty), (rust_name, rust_ty));
        assert_eq!(*offset, documented, "{name} in WESL");
        assert_eq!(rust_offset, documented, "{name} in Rust");
    }
    assert_eq!((size, size_of::<Solid3d>()), (80, 80));

    // The count starts at byte 0. After padding, the first 80-byte shape starts at byte 16.
    let (fields, _) = layout("SceneSolids");
    let fields: Vec<_> = fields.iter().map(|f| (f.0.as_str(), f.1, f.2)).collect();
    assert_eq!(fields, [("count", "u32", 0), ("solids", "array", 16)]);
    assert_eq!(SceneSolids::buffer_size(1), 96);
    assert_eq!(SceneSolids::buffer_size(2), 176);
}

/// Returns the bytes WebGPU counts against the workgroup memory limit for shader `name` at
/// entry point `entry`. Use `lanes` invocations per workgroup and `words` 32-bit scratch words.
fn workgroup_bytes(name: &str, entry: &str, lanes: u32, words: u32) -> u32 {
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
        Some((naga::ShaderStage::Compute, entry)),
        &constants,
    )
    .unwrap();

    // WebGPU rounds each variable's size up to a multiple of 16 bytes.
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
fn scratch_users_declare_no_other_workgroup_memory() {
    // Only the scratch array and its allocator should count toward the workgroup limit.
    // Round the array size up to a multiple of 16 bytes and add 32 bytes for the allocator.
    // Shader tests check that the array holds enough for each operation.
    for (name, words) in [("rope", 3), ("rigged_tree", 7), ("soft_body", 4)] {
        for lanes in [7, 64, 256] {
            assert_eq!(
                workgroup_bytes(name, "main", lanes, words * lanes),
                (words * lanes * 4).next_multiple_of(16) + 32,
                "{name} with {lanes} lanes"
            );
        }
    }

    // At 677 points, cloth needs 6 words per point and 22 words for pins.
    // Including the allocator leaves 16 of WebGPU's guaranteed 16384 bytes. One
    // more point needs 24 bytes, so 677 is the largest sheet that fits.
    assert_eq!(
        workgroup_bytes("cloth", "main", 256, 6 * 677 + 22),
        (6 * 677 + 22) * 4 + 32
    );

    // The full ship's 27 bodies use 17 scratch words each. Summing the loads needs another 4
    // words per invocation.
    let words = 17 * 27 + 4 * 64;
    assert_eq!(
        workgroup_bytes("rigging", "main", 64, words),
        (words * 4).next_multiple_of(16) + 32
    );

    // Check each pressure pass with the number of scratch words it asks callers to reserve.
    for (entry, lanes, words) in [
        ("relax", 256, 1000),
        ("relax_coarse", 256, 1000),
        ("correct", 256, 1064),
        ("gather", 64, 256),
    ] {
        assert_eq!(
            workgroup_bytes("gas_pressure", entry, lanes, words),
            words * 4 + 32,
            "{entry}"
        );
    }
}

#[test]
fn building_blocks_do_not_depend_on_effects_or_scratch_memory() {
    // Only the pressure solver may use scratch memory outside `effects`. Like the other
    // building blocks, it must work without importing any effects.
    let solver = root().join("shaders/solvers/gas_pressure.wesl");
    let library = root().join("shaders");
    let effects = library.join("effects");
    let (effects, blocks): (Vec<_>, Vec<_>) = shaders(&library)
        .into_iter()
        .partition(|file| file.starts_with(&effects));
    assert!(!effects.is_empty() && !blocks.is_empty());

    for file in blocks {
        // Parse and print the shader so comments and spacing cannot affect the name checks.
        let source = fs::read_to_string(&file).unwrap();
        let module: wesl::syntax::TranslationUnit = source.parse().unwrap();
        let imports: String = module.imports.iter().map(ToString::to_string).collect();
        let code = module.to_string();
        for name in ["effects", "scratch"] {
            if name == "scratch" && file == solver {
                continue;
            }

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
    // Only `host` functions can take pointers, and only to read an application's storage
    // buffer. Other functions must work with values the application supplies directly.
    let host = root().join("shaders/host");
    let mut host_pointers = 0;
    for (file, module) in library() {
        for function in functions(&module) {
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

        // Check parsed imports and code so a comment mentioning the host cannot trigger a
        // failure.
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
    // Released Naga lacks the fork's support for storage pointer parameters. Check both a
    // custom buffer and the shared list without passing pointers. The tumble demo uses its
    // `own_loop` shaders in browsers with the same restriction.
    let tests = root().join("tests/shaders");
    let demos = root().join("examples/shaders");
    for (dir, name) in [
        (&tests, "gas"),
        (&demos, "gas_passes"),
        (&demos, "gas_balance_slow"),
        (&tests, "solid"),
        (&tests, "scene_portable"),
        (&demos, "tumble_grass"),
        (&demos, "tumble_leaves"),
        (&demos, "tumble_smoke_step"),
        (&demos, "tumble_smoke_draw"),
        (&demos, "tumble_draw"),
    ] {
        let wgsl = compile_with(dir, name, &["own_loop"]);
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

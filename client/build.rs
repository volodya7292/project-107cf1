use shader_ids::shader_variant;
use std::{
    env,
    path::{Path, PathBuf},
};

fn main() {
    println!("cargo:rerun-if-changed=src/rendering/shaders");
    // Included by the shaders above
    println!("cargo:rerun-if-changed=engine/shaders");
    println!("cargo:rerun-if-changed=res/");

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let target_dir = out_dir
        .ancestors()
        .find(|p| p.file_name().is_some_and(|name| name == "build"))
        .and_then(|p| p.parent())
        .expect("failed to locate cargo profile directory from OUT_DIR");

    // Constants shared by the shaders and the client
    bindgen::Builder::default()
        .header("src/rendering/shaders/vertex_packing.h")
        .generate()
        .expect("failed to read vertex_packing.h")
        .write_to_file(out_dir.join("vertex_packing.rs"))
        .unwrap();
    bindgen::Builder::default()
        .header("src/rendering/shaders/precipitation.h")
        .generate()
        .expect("failed to read precipitation.h")
        .write_to_file(out_dir.join("precipitation.rs"))
        .unwrap();

    common::shader_compiler::compile_shader_bundles(
        Path::new("src/rendering/shaders"),
        Path::new("res/shaders"),
        &out_dir.join("shaders_cache"),
        &shader_variant::ALL.iter().cloned().collect(),
        &[Path::new("engine/shaders")],
    );

    common::compile_shaders(
        "src/rendering/shaders/post_process",
        "res/shaders/post_process",
        &[Path::new("src/rendering/shaders"), Path::new("engine/shaders")],
    );

    common::encode_resources("res", &target_dir.join("resources"));
}

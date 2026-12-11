use std::env;
use std::path::PathBuf;
use std::process::Command;

fn compile_metal_shader(src: &str, out_air: &PathBuf, fast_math: bool) {
    let mut cmd = Command::new("xcrun");
    cmd.args(["-sdk", "macosx", "metal", "-O3"]);
    if fast_math {
        cmd.arg("-ffast-math");
    } else {
        cmd.arg("-fno-fast-math");
    }
    let status = cmd
        .args(["-c", src, "-o"])
        .arg(out_air)
        .status()
        .expect("failed to invoke xcrun metal (is Xcode MetalToolchain installed?)");
    assert!(
        status.success(),
        "xcrun metal failed on {src} with status {status}"
    );
}

fn main() {
    println!("cargo:rerun-if-changed=objc/metal4_bridge.h");
    println!("cargo:rerun-if-changed=objc/metal4_bridge.m");
    println!("cargo:rerun-if-changed=objc/qwen3_engine.h");
    println!("cargo:rerun-if-changed=objc/qwen3_engine.m");
    println!("cargo:rerun-if-changed=objc/qwen3_draft.h");
    println!("cargo:rerun-if-changed=objc/qwen3_draft.m");
    println!("cargo:rerun-if-changed=objc/qwen4_engine.h");
    println!("cargo:rerun-if-changed=objc/qwen4_engine.m");
    println!("cargo:rerun-if-changed=shaders/probe.metal");
    println!("cargo:rerun-if-changed=shaders/qwen3_moe.metal");
    println!("cargo:rerun-if-changed=shaders/qwen3_draft.metal");
    println!("cargo:rerun-if-changed=shaders/qwen4_moe.metal");
    println!("cargo:rerun-if-changed=shaders/qwen4_indexer.metal");

    // 1. Compile Objective-C Metal 4 bridge + Qwen3 & Qwen4 engines (ARC enabled).
    cc::Build::new()
        .file("objc/metal4_bridge.m")
        .file("objc/qwen3_engine.m")
        .file("objc/qwen3_draft.m")
        .file("objc/qwen4_engine.m")
        .include("objc")
        .flag("-fobjc-arc")
        .flag("-Wall")
        .flag("-Wextra")
        .flag("-Wno-unused-parameter")
        .compile("studio_metal4_bridge");

    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=Foundation");

    // 2. Offline compile all Metal shaders -> .air -> single studio_kernels.metallib.
    //    Keep -ffast-math OFF for qwen4_indexer.metal so exact FP32 indexer block scoring
    //    and top-512 selection parity hold without compiler reassociation.
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR missing"));
    let probe_air = out_dir.join("probe.air");
    let qwen3_air = out_dir.join("qwen3_moe.air");
    let draft_air = out_dir.join("qwen3_draft.air");
    let qwen4_moe_air = out_dir.join("qwen4_moe.air");
    let qwen4_idx_air = out_dir.join("qwen4_indexer.air");
    let metallib_path = out_dir.join("studio_kernels.metallib");

    compile_metal_shader("shaders/probe.metal", &probe_air, true);
    compile_metal_shader("shaders/qwen3_moe.metal", &qwen3_air, true);
    compile_metal_shader("shaders/qwen3_draft.metal", &draft_air, true);
    compile_metal_shader("shaders/qwen4_moe.metal", &qwen4_moe_air, true);
    compile_metal_shader("shaders/qwen4_indexer.metal", &qwen4_idx_air, false);

    let status = Command::new("xcrun")
        .args(["-sdk", "macosx", "metallib"])
        .arg(&probe_air)
        .arg(&qwen3_air)
        .arg(&draft_air)
        .arg(&qwen4_moe_air)
        .arg(&qwen4_idx_air)
        .arg("-o")
        .arg(&metallib_path)
        .status()
        .expect("failed to invoke xcrun metallib");
    assert!(
        status.success(),
        "xcrun metallib failed with status {status}"
    );
}

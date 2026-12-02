use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=objc/metal4_bridge.h");
    println!("cargo:rerun-if-changed=objc/metal4_bridge.m");
    println!("cargo:rerun-if-changed=shaders/probe.metal");

    // 1. Compile Objective-C Metal 4 bridge (ARC enabled, macOS Metal 4 SDK).
    cc::Build::new()
        .file("objc/metal4_bridge.m")
        .include("objc")
        .flag("-fobjc-arc")
        .flag("-Wall")
        .flag("-Wextra")
        .flag("-Wno-unused-parameter")
        .compile("studio_metal4_bridge");

    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=Foundation");

    // 2. Offline compile Metal shaders -> .air -> .metallib (zero runtime compile latency).
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR missing"));
    let air_path = out_dir.join("probe.air");
    let metallib_path = out_dir.join("studio_kernels.metallib");

    let status = Command::new("xcrun")
        .args([
            "-sdk",
            "macosx",
            "metal",
            "-O3",
            "-ffast-math",
            "-c",
            "shaders/probe.metal",
            "-o",
        ])
        .arg(&air_path)
        .status()
        .expect("failed to invoke xcrun metal (is Xcode MetalToolchain installed?)");
    assert!(
        status.success(),
        "xcrun metal failed with status {status}"
    );

    let status = Command::new("xcrun")
        .args(["-sdk", "macosx", "metallib"])
        .arg(&air_path)
        .arg("-o")
        .arg(&metallib_path)
        .status()
        .expect("failed to invoke xcrun metallib");
    assert!(
        status.success(),
        "xcrun metallib failed with status {status}"
    );
}

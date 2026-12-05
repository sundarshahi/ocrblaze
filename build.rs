fn main() {
    // The `decode` feature's C shim: calls the libjpeg-turbo and libwebp Pillow ships, the way Pillow calls them.
    #[cfg(feature = "decode")]
    {
        println!("cargo:rerun-if-changed=src/decode_c");
        cc::Build::new()
            .file("src/decode_c/shim.c")
            .include("src/decode_c/include")
            .opt_level(2)
            .warnings(false)
            .compile("shim");
    }
    // The macOS ONNX Runtime that `download-binaries` links in calls ___isPlatformVersionAtLeast (CoreML's
    // @available checks), which lives in clang's compiler-rt; rustc links with -nodefaultlibs, so add it.
    #[cfg(feature = "download-binaries")]
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        let dir = std::process::Command::new("xcrun").args(["clang", "--print-resource-dir"]).output();
        if let Some(out) = dir.ok().filter(|o| o.status.success()) {
            let dir = String::from_utf8_lossy(&out.stdout).trim().to_string();
            println!("cargo:rustc-link-search=native={dir}/lib/darwin");
            println!("cargo:rustc-link-lib=static=clang_rt.osx");
        }
    }
}

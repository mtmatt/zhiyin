use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo::rustc-check-cfg=cfg(kani)");
    println!("cargo:rerun-if-env-changed=ZHIYIN_LLAMA_STATIC_DIR");
    println!("cargo:rerun-if-env-changed=ZHIYIN_LLAMA_METAL");

    if env::var_os("CARGO_FEATURE_STATIC_LLAMA").is_some() {
        let dir = env::var("ZHIYIN_LLAMA_STATIC_DIR").unwrap_or_else(|_| {
            panic!(
                "Feature `static-llama` requires ZHIYIN_LLAMA_STATIC_DIR pointing to built libllama.a/libggml*.a"
            )
        });
        let lib_dir = PathBuf::from(&dir);
        println!("cargo:rustc-link-search=native={}", lib_dir.display());
        println!("cargo:rustc-link-lib=static=llama");
        println!("cargo:rustc-link-lib=static=ggml");
        println!("cargo:rustc-link-lib=static=ggml-base");
        println!("cargo:rustc-link-lib=static=ggml-cpu");

        let use_metal = env::var("ZHIYIN_LLAMA_METAL")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(cfg!(target_os = "macos"));

        if cfg!(target_os = "macos") || cfg!(target_os = "ios") {
            println!("cargo:rustc-link-lib=c++");
            println!("cargo:rustc-link-lib=framework=Foundation");
            println!("cargo:rustc-link-lib=framework=Accelerate");
            if use_metal {
                println!("cargo:rustc-link-lib=static=ggml-metal");
                println!("cargo:rustc-link-lib=framework=Metal");
                println!("cargo:rustc-link-lib=framework=MetalKit");
            }
        } else if cfg!(target_os = "linux") {
            println!("cargo:rustc-link-lib=stdc++");
        }
    }
}

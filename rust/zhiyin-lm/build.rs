use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn resolve_static_dir(raw: &str) -> PathBuf {
    let p = PathBuf::from(raw);
    if p.is_dir() {
        return p.canonicalize().unwrap_or(p);
    }
    if !p.is_absolute() {
        if let Ok(manifest_dir) = env::var("CARGO_MANIFEST_DIR") {
            let mdir = Path::new(&manifest_dir);
            for anc in [mdir.parent(), mdir.parent().and_then(Path::parent)] {
                if let Some(base) = anc {
                    let cand = base.join(&p);
                    if cand.is_dir() {
                        return cand.canonicalize().unwrap_or(cand);
                    }
                }
            }
        }
    }
    p
}

/// Locate Apple Clang's `lib/darwin` directory containing `libclang_rt.{osx,ios,iossim}.a`.
/// Needed when linking Objective-C static archives (such as `libggml-metal.a`) that emit
/// `___isPlatformVersionAtLeast` from `@available(...)` checks, because `rustc` passes
/// `-nodefaultlibs` to `cc`.
fn find_apple_clang_rt_dir() -> Option<PathBuf> {
    let probes: &[(&str, &[&str])] = &[
        ("xcrun", &["clang", "--print-resource-dir"]),
        ("clang", &["--print-resource-dir"]),
    ];
    for &(prog, args) in probes {
        if let Ok(out) = Command::new(prog).args(args).output() {
            if out.status.success() {
                let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
                let dir = PathBuf::from(s).join("lib/darwin");
                if dir.is_dir() {
                    return Some(dir);
                }
            }
        }
    }
    None
}

fn main() {
    println!("cargo::rustc-check-cfg=cfg(kani)");
    println!("cargo::rustc-check-cfg=cfg(static_metal)");
    println!("cargo:rerun-if-env-changed=ZHIYIN_LLAMA_STATIC_DIR");
    println!("cargo:rerun-if-env-changed=ZHIYIN_LLAMA_METAL");

    if env::var_os("CARGO_FEATURE_STATIC_LLAMA").is_some() {
        let dir = env::var("ZHIYIN_LLAMA_STATIC_DIR").unwrap_or_else(|_| {
            panic!(
                "Feature `static-llama` requires ZHIYIN_LLAMA_STATIC_DIR pointing to built libllama.a/libggml*.a \
                 (run tools/build_llama_static.sh macos-metal or macos-cpu)"
            )
        });
        let lib_dir = resolve_static_dir(&dir);
        if !lib_dir.is_dir() {
            panic!(
                "ZHIYIN_LLAMA_STATIC_DIR does not exist or is not a directory: {} (resolved: {})",
                dir,
                lib_dir.display()
            );
        }

        let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
        let target_abi = env::var("CARGO_CFG_TARGET_ABI").unwrap_or_default();
        let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();

        let find_archive = |name: &str| -> Option<PathBuf> {
            let candidates: Vec<String> = if target_os == "windows" {
                vec![format!("{name}.lib"), format!("lib{name}.a")]
            } else {
                vec![format!("lib{name}.a")]
            };
            candidates
                .into_iter()
                .map(|file| lib_dir.join(file))
                .find(|p| p.is_file())
        };

        let required = ["llama", "ggml", "ggml-cpu", "ggml-base"];
        for lib in required {
            let path = find_archive(lib).unwrap_or_else(|| {
                let expected = if target_os == "windows" {
                    format!("{lib}.lib or lib{lib}.a")
                } else {
                    format!("lib{lib}.a")
                };
                panic!(
                    "Missing required static archive {} in {} (run tools/build_llama_static.sh)",
                    expected,
                    lib_dir.display()
                );
            });
            println!("cargo:rerun-if-changed={}", path.display());
        }

        let metal_archive = find_archive("ggml-metal");
        let has_metal_archive = metal_archive.is_some();
        let use_metal = match env::var("ZHIYIN_LLAMA_METAL") {
            Ok(v) => {
                let enabled = v != "0" && !v.eq_ignore_ascii_case("false");
                if enabled && !has_metal_archive {
                    panic!(
                        "ZHIYIN_LLAMA_METAL={} requested, but ggml-metal archive was not found in {}",
                        v,
                        lib_dir.display()
                    );
                }
                enabled
            }
            Err(_) => has_metal_archive,
        };
        if use_metal {
            if let Some(ref p) = metal_archive {
                println!("cargo:rerun-if-changed={}", p.display());
            }
            println!("cargo::rustc-cfg=static_metal");
            let build_info = lib_dir.join("BUILD_INFO.txt");
            println!("cargo:rerun-if-changed={}", build_info.display());
            let build_info = std::fs::read_to_string(build_info).unwrap_or_default();
            if !build_info.contains("metal_registration=on-demand") {
                println!(
                    "cargo:warning=the archives in {} start Metal even for models on the CPU \
                     (about 70 MiB, and 12 s the first time); build them again: tools/build_llama_static.sh macos-metal",
                    lib_dir.display()
                );
            }
        }

        let blas_archive = find_archive("ggml-blas");
        let has_blas_archive = blas_archive.is_some();
        if let Some(ref p) = blas_archive {
            println!("cargo:rerun-if-changed={}", p.display());
        }

        println!("cargo:rustc-link-search=native={}", lib_dir.display());
        println!("cargo:rustc-link-lib=static=llama");
        println!("cargo:rustc-link-lib=static=ggml");
        println!("cargo:rustc-link-lib=static=ggml-cpu");
        if use_metal {
            println!("cargo:rustc-link-lib=static=ggml-metal");
        }
        if has_blas_archive {
            println!("cargo:rustc-link-lib=static=ggml-blas");
        }
        println!("cargo:rustc-link-lib=static=ggml-base");

        match target_os.as_str() {
            "macos" | "ios" => {
                println!("cargo:rustc-link-lib=c++");
                if use_metal {
                    println!("cargo:rustc-link-lib=framework=Metal");
                    println!("cargo:rustc-link-lib=framework=Foundation");
                    println!("cargo:rustc-link-lib=framework=MetalKit");
                    if let Some(rt_dir) = find_apple_clang_rt_dir() {
                        let rt_lib = match (target_os.as_str(), target_abi.as_str()) {
                            ("macos", _) => "clang_rt.osx",
                            ("ios", "sim") => "clang_rt.iossim",
                            ("ios", _) => "clang_rt.ios",
                            _ => "",
                        };
                        if !rt_lib.is_empty() && rt_dir.join(format!("lib{rt_lib}.a")).is_file() {
                            println!("cargo:rustc-link-search=native={}", rt_dir.display());
                            println!("cargo:rustc-link-lib=static:-bundle={rt_lib}");
                        }
                    }
                }
                if has_blas_archive {
                    println!("cargo:rustc-link-lib=framework=Accelerate");
                }
            }
            "linux" => {
                println!("cargo:rustc-link-lib=stdc++");
            }
            "windows" if target_env == "gnu" => {
                println!("cargo:rustc-link-lib=stdc++");
            }
            _ => {}
        }
    }
}

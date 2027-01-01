//! `c_api` against `include/zhiyin_core.h`: the same functions, with structs laid
//! out as the C compiler does.

use std::collections::BTreeSet;
use std::fmt::Write;
use std::fs;
use std::mem::{align_of, offset_of, size_of};
use std::path::{Path, PathBuf};
use std::process::Command;

use zhiyin_core::c_api::*;

mod common;
use common::TempFolder;

fn header() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("include/zhiyin_core.h")
}

/// The functions' names. A test that uses it links only if each is a symbol of
/// the library.
macro_rules! exported {
    ($($function:ident),* $(,)?) => {{
        mod symbols {
            extern "C" {
                $(pub fn $function();)*
            }
        }
        [$((stringify!($function), symbols::$function as *const ())),*]
    }};
}

#[test]
fn every_function_of_the_header_is_exported() {
    let exported = exported![
        zy_api_version,
        zy_engine_default_config,
        zy_engine_last_error,
        zy_engine_create,
        zy_engine_destroy,
        zy_lm_create,
        zy_lm_destroy,
        zy_engine_set_lm,
        zy_ngram_open,
        zy_ngram_destroy,
        zy_engine_set_ngram,
        zy_engine_attach_lm,
        zy_engine_attach_ngram,
        zy_engine_has_lm,
        zy_engine_is_degraded,
        zy_engine_rank,
        zy_engine_set_context,
        zy_engine_observe_context,
        zy_engine_commit,
        zy_engine_commit_english,
        zy_engine_commit_text,
        zy_engine_undo,
        zy_engine_boost_text,
        zy_engine_set_screen_text,
        zy_engine_save,
        zy_engine_trim,
        zy_engine_precompute,
        zy_engine_request_json,
        zy_engine_state_json,
    ];
    assert!(std::hint::black_box(exported)
        .iter()
        .all(|(_, address)| !address.is_null()));
    let exported: BTreeSet<&str> = exported.iter().map(|(name, _)| *name).collect();
    let text = fs::read_to_string(header()).unwrap();
    // A declaration starts its line with the type it returns.
    let declared: BTreeSet<&str> = text
        .lines()
        .filter(|line| line.starts_with(|c: char| c.is_ascii_alphabetic()))
        .filter_map(|line| line.split_once('('))
        .filter_map(|(start, _)| start.rsplit([' ', '*']).next())
        .filter(|name| name.starts_with("zy_"))
        .collect();
    assert_eq!(declared.len(), 29);
    assert_eq!(exported, declared);
}

macro_rules! layout {
    ($out:expr, $program:expr, $type:ident { $($field:ident),* $(,)? }) => {
        writeln!($out, "{} {}", size_of::<$type>(), align_of::<$type>()).unwrap();
        let name = stringify!($type);
        writeln!($program, "printf(\"%zu %zu\\n\", sizeof({name}), _Alignof({name}));").unwrap();
        $(
            let field = stringify!($field);
            writeln!($out, "{field} {}", offset_of!($type, $field)).unwrap();
            writeln!($program, "printf(\"{field} %zu\\n\", offsetof({name}, {field}));").unwrap();
        )*
    };
}

macro_rules! constants {
    ($out:expr, $program:expr, $($constant:ident),* $(,)?) => {
        $(
            let name = stringify!($constant);
            writeln!($out, "{name} {}", $constant).unwrap();
            writeln!($program, "printf(\"{name} %d\\n\", (int){name});").unwrap();
        )*
    };
}

#[test]
fn structs_and_constants_are_as_the_c_compiler_has_them() {
    let (mut ours, mut program) = (String::new(), String::new());
    layout!(
        ours,
        program,
        ZyEngineConfig {
            api_version,
            data_dir,
            lexicon_mmap,
            ngram_mmap,
            personal_path,
            config_path,
            builtin_packs_dir,
            user_packs_dir,
            messages_path,
            log_path,
            v03_dir,
            overrides_json,
            top_k,
            exact_top,
            prefix_budget,
            max_prefix_cache,
            enable_swaps,
            enable_fuzzy,
            enable_ngram_fusion,
            load_enabled_packs,
        }
    );
    layout!(
        ours,
        program,
        ZyRankResult {
            candidates,
            count,
            total_ms,
            lm_ms,
            scored,
            degraded,
        }
    );
    constants!(
        ours,
        program,
        ZY_API_VERSION,
        ZY_OK,
        ZY_ERR_INVALID_ARG,
        ZY_ERR_IO,
        ZY_ERR_MODEL,
        ZY_ERR_PANIC,
        ZY_ERR_DEGRADED,
        ZY_ERR_INTERNAL,
        ZY_BACKEND_CPU,
        ZY_BACKEND_METAL,
        ZY_BACKEND_AUTO,
        ZY_TRIM_LIGHT,
        ZY_TRIM_AGGRESSIVE,
        ZY_TRIM_UNLOAD_LM,
        ZY_PRECOMPUTE_AFTER_CONTEXT,
        ZY_PRECOMPUTE_FOR_SYMBOL,
        ZY_PRECOMPUTE_FOR_CANDIDATES,
    );
    writeln!(
        program,
        "return sizeof(ZyStatus) == {} ? 0 : 1;",
        size_of::<ZyStatus>()
    )
    .unwrap();

    let folder = TempFolder::new("c_layout");
    let (source, binary) = (folder.0.join("layout.c"), folder.0.join("layout"));
    let includes = "#include <stddef.h>\n#include <stdio.h>\n#include \"zhiyin_core.h\"\n";
    fs::write(
        &source,
        format!("{includes}int main(void) {{\n{program}}}\n"),
    )
    .unwrap();
    let compiled = Command::new("cc")
        .arg("-I")
        .arg(header().parent().unwrap())
        .args([&source, Path::new("-o"), &binary])
        .status();
    let Ok(compiled) = compiled else {
        eprintln!("skipped: there is no C compiler");
        return;
    };
    assert!(compiled.success(), "the header does not compile");
    let ran = Command::new(&binary).output().unwrap();
    assert!(ran.status.success(), "ZyStatus has another size");
    // On Windows the C runtime writes "\n" to stdout as "\r\n".
    let theirs = String::from_utf8(ran.stdout).unwrap().replace("\r\n", "\n");
    assert_eq!(ours, theirs);
}

#[test]
fn the_default_config_is_the_documented_one() {
    let config = zy_engine_default_config();
    assert_eq!(config.api_version, zy_api_version());
    assert!(config.data_dir.is_null() && config.ngram_mmap.is_null());
    assert!(config.top_k <= 0 && config.exact_top < 0 && config.prefix_budget < 0);
    assert!(config.enable_swaps && config.enable_fuzzy);
    assert!(config.enable_ngram_fusion && config.load_enabled_packs);
}

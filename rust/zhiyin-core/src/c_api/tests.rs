use std::fs;

use super::*;
use crate::engine::tests::{lexicon_file, Mood, Watch};
use crate::test_support::small::TempFolder;

/// An engine from `zy_engine_create`, freed when dropped.
struct Handle {
    eng: *mut ZyEngine,
    _folder: TempFolder,
}

impl Drop for Handle {
    fn drop(&mut self) {
        unsafe { zy_engine_destroy(self.eng) };
    }
}

fn c(text: &str) -> CString {
    CString::new(text).unwrap()
}

unsafe fn text<'a>(text: *const c_char) -> &'a str {
    CStr::from_ptr(text).to_str().unwrap()
}

fn create(name: &str) -> Handle {
    let folder = TempFolder::new(name);
    let mut path = c(lexicon_file(&folder).to_str().unwrap()).into_bytes_with_nul();
    let config = ZyEngineConfig {
        lexicon_mmap: path.as_ptr().cast(),
        ..zy_engine_default_config()
    };
    let mut eng = ptr::null_mut();
    let status = unsafe { zy_engine_create(&config, &mut eng) };
    assert_eq!(status, ZY_OK);
    path.fill(b'x'); // the engine has its own copy
    Handle {
        eng,
        _folder: folder,
    }
}

/// The status, the candidates, and whether the result says it is degraded.
fn rank(eng: *mut ZyEngine, symbols: &str, raw_keys: Option<&str>) -> (i32, Vec<String>, bool) {
    let (symbols, raw_keys) = (c(symbols), raw_keys.map(c));
    let raw_keys = raw_keys.as_ref().map_or(ptr::null(), |keys| keys.as_ptr());
    let mut result = ptr::null();
    unsafe {
        let status = zy_engine_rank(eng, symbols.as_ptr(), raw_keys, &mut result);
        let result = &*result;
        let places = std::slice::from_raw_parts(result.candidates, result.count);
        let words = places.iter().map(|&word| text(word).to_string()).collect();
        (status, words, result.degraded)
    }
}

fn request(eng: *mut ZyEngine, json: &str) -> (i32, Value) {
    let (json, mut answer) = (c(json), ptr::null());
    unsafe {
        let status = zy_engine_request_json(eng, json.as_ptr(), &mut answer);
        (status, serde_json::from_str(text(answer)).unwrap())
    }
}

fn last_error(eng: *const ZyEngine) -> String {
    unsafe { text(zy_engine_last_error(eng)).to_string() }
}

#[test]
fn keys_are_ranked() {
    let handle = create("c_rank");
    let (status, words, is_degraded) = rank(handle.eng, "ㄇㄊ", None);
    assert_eq!(
        (status, words[0].as_str(), is_degraded),
        (ZY_OK, "明天", false)
    );
    assert_eq!(rank(handle.eng, "ㄇㄊ", Some("")).1, words);
    assert_eq!(rank(handle.eng, "", None), (ZY_OK, vec![], false));
    assert_eq!(last_error(handle.eng), "");
}

#[test]
fn a_panic_of_the_lm_leaves_candidates_and_a_degraded_engine() {
    let handle = create("c_panic");
    let by_frequency = rank(handle.eng, "ㄇㄊ", None).1;
    let watch = Watch::default();
    unsafe { (*handle.eng).engine.attach_lm(watch.lm()).unwrap() };
    assert!(unsafe { zy_engine_has_lm(handle.eng) });
    watch.mood.set(Mood::Panics);
    let expected = (ZY_ERR_DEGRADED, by_frequency.clone(), true);
    assert_eq!(rank(handle.eng, "ㄇㄊ", None), expected);
    assert!(last_error(handle.eng).contains("panicked at"));
    assert!(unsafe { zy_engine_is_degraded(handle.eng) && !zy_engine_has_lm(handle.eng) });
    assert_eq!(rank(handle.eng, "ㄇㄊ", None), (ZY_OK, by_frequency, true));
}

#[test]
fn a_panic_outside_the_engine_marks_the_last_ranking() {
    let handle = create("c_panic_outside");
    let (keys, mut result) = (c("ㄇㄊ"), ptr::null());
    unsafe {
        zy_engine_rank(handle.eng, keys.as_ptr(), ptr::null(), &mut result);
        assert!(!(*result).degraded);
        let status = with_engine(handle.eng, |_| panic!("not caught by the engine"));
        assert_eq!(status, ZY_ERR_DEGRADED);
        assert!((*result).degraded && zy_engine_is_degraded(handle.eng));
        assert_eq!(text(*(*result).candidates), "明天");
    }
}

/// An LM that panics from now on.
fn attach_panicking_lm(handle: &Handle) {
    let watch = Watch::default();
    unsafe { (*handle.eng).engine.attach_lm(watch.lm()).unwrap() };
    watch.mood.set(Mood::Panics);
}

#[test]
fn a_request_that_meets_a_panic_is_answered() {
    let handle = create("c_panic_request");
    for json in [
        r#"{"op": "rank", "symbols": "ㄇㄊ"}"#,
        r#"{"op": "rank", "symbols": "ㄇㄊ", "context": "我們"}"#,
    ] {
        attach_panicking_lm(&handle);
        let (status, answer) = request(handle.eng, json);
        assert_eq!(status, ZY_ERR_DEGRADED);
        assert_eq!(answer["candidates"][0], "明天", "{json}");
    }
}

/// What the LM does not survive is done all the same, and the answer says so.
#[test]
fn a_change_that_meets_a_panic_is_made() {
    let handle = create("c_panic_change");
    attach_panicking_lm(&handle);
    let (status, answer) = request(handle.eng, r#"{"op": "commit", "word": "明天"}"#);
    assert_eq!((status, &answer["ok"]), (ZY_ERR_DEGRADED, &json!(true)));

    attach_panicking_lm(&handle);
    let mut undone = ptr::null();
    unsafe {
        assert_eq!(zy_engine_undo(handle.eng, &mut undone), ZY_ERR_DEGRADED);
        assert_eq!(text(undone), "明天");
        assert_eq!(zy_engine_undo(handle.eng, &mut undone), ZY_OK);
        assert!(undone.is_null(), "it was undone once already");
    }
}

#[test]
fn nothing_is_asked_of_no_engine() {
    let none: *mut ZyEngine = ptr::null_mut();
    let word = c("明天");
    let mut result = ptr::null();
    let mut out = ptr::null();
    unsafe {
        let word = word.as_ptr();
        let statuses = [
            zy_engine_set_lm(none, ptr::null_mut()),
            zy_engine_set_ngram(none, ptr::null_mut()),
            zy_engine_attach_lm(none, word, word, word, 0, 0, 0),
            zy_engine_attach_ngram(none, word),
            zy_engine_rank(none, word, word, &mut result),
            zy_engine_set_context(none, word, word, 0, 0),
            zy_engine_observe_context(none, word, 0),
            zy_engine_commit(none, word, word),
            zy_engine_commit_english(none, word),
            zy_engine_commit_text(none, word),
            zy_engine_undo(none, &mut out),
            zy_engine_boost_text(none, word, 1.0),
            zy_engine_set_screen_text(none, word),
            zy_engine_save(none),
            zy_engine_trim(none, 0),
            zy_engine_precompute(none, 0, word),
            zy_engine_request_json(none, word, &mut out),
            zy_engine_state_json(none, &mut out),
        ];
        assert_eq!(statuses, [ZY_ERR_INVALID_ARG; 18]);
        assert!(result.is_null() && out.is_null());
        assert!(!zy_engine_has_lm(none) && !zy_engine_is_degraded(none));
        assert_eq!(last_error(none), "the engine is NULL");
        zy_engine_destroy(none);
        zy_lm_destroy(ptr::null_mut());
        zy_ngram_destroy(ptr::null_mut());
    }
}

#[test]
fn bad_arguments_are_errors() {
    let handle = create("c_bad_arguments");
    let eng = handle.eng;
    let bad_utf8 = [0xffu8 as c_char, 0];
    let (word, tab, two) = (c("明天"), c("a\tb"), c("ㄇㄊ"));
    let null = ptr::null();
    unsafe {
        let mut result = ptr::null();
        for symbols in [null, bad_utf8.as_ptr()] {
            assert_eq!(
                zy_engine_rank(eng, symbols, null, &mut result),
                ZY_ERR_INVALID_ARG
            );
            assert_eq!((*result).count, 0);
        }
        let statuses = [
            zy_engine_rank(eng, word.as_ptr(), null, ptr::null_mut()),
            zy_engine_set_lm(eng, ptr::null_mut()),
            zy_engine_set_ngram(eng, ptr::null_mut()),
            zy_engine_attach_lm(eng, null, null, null, 0, 0, 0),
            zy_engine_attach_lm(eng, word.as_ptr(), null, word.as_ptr(), 9, 0, 0),
            zy_engine_set_context(eng, null, null, -1, -1),
            zy_engine_observe_context(eng, bad_utf8.as_ptr(), -1),
            zy_engine_commit(eng, tab.as_ptr(), null),
            zy_engine_commit_english(eng, tab.as_ptr()),
            zy_engine_commit_text(eng, tab.as_ptr()),
            zy_engine_undo(eng, ptr::null_mut()),
            zy_engine_trim(eng, 3),
            zy_engine_precompute(eng, 3, null),
            zy_engine_precompute(eng, ZY_PRECOMPUTE_FOR_SYMBOL, null),
            zy_engine_precompute(eng, ZY_PRECOMPUTE_FOR_SYMBOL, two.as_ptr()),
            zy_engine_request_json(eng, null, ptr::null_mut()),
            zy_engine_state_json(eng, ptr::null_mut()),
        ];
        assert_eq!(statuses, [ZY_ERR_INVALID_ARG; 17]);
        assert_ne!(last_error(eng), "");
        assert_eq!(zy_engine_trim(eng, 0), ZY_OK);
        assert_eq!(last_error(eng), "");
        assert!(!zy_engine_is_degraded(eng));
    }
}

#[test]
fn an_engine_that_cannot_be_made_says_why() {
    let nowhere = c("/nonexistent/file");
    let mut eng = ptr::null_mut();
    unsafe {
        let mut config = zy_engine_default_config();
        assert_eq!(zy_engine_create(&config, &mut eng), ZY_ERR_INVALID_ARG);
        config.lexicon_mmap = nowhere.as_ptr();
        assert_eq!(zy_engine_create(&config, &mut eng), ZY_ERR_IO);
        assert!(last_error(ptr::null()).contains("/nonexistent/file"));
        config.api_version = 2;
        assert_eq!(zy_engine_create(&config, &mut eng), ZY_ERR_INVALID_ARG);
        assert_eq!(zy_engine_create(ptr::null(), &mut eng), ZY_ERR_INVALID_ARG);
        assert_eq!(
            zy_engine_create(&config, ptr::null_mut()),
            ZY_ERR_INVALID_ARG
        );
        assert!(eng.is_null());

        let (mut lm, mut ngram) = (ptr::null_mut(), ptr::null_mut());
        let path = nowhere.as_ptr();
        assert_eq!(
            zy_lm_create(path, ptr::null(), path, 0, 0, 0, &mut lm),
            ZY_ERR_IO
        );
        assert_eq!(zy_ngram_open(path, &mut ngram), ZY_ERR_IO);
        assert!(lm.is_null() && ngram.is_null());
    }
}

#[test]
fn errors_without_an_engine_are_each_threads_own() {
    let status = unsafe { zy_engine_save(ptr::null_mut()) };
    assert_eq!(status, ZY_ERR_INVALID_ARG);
    std::thread::spawn(|| assert_eq!(last_error(ptr::null()), ""))
        .join()
        .unwrap();
    assert_eq!(last_error(ptr::null()), "the engine is NULL");
}

#[test]
fn each_output_outlives_the_others() {
    let handle = create("c_buffers");
    let (keys, word, ping) = (c("ㄇㄊ"), c("明天"), c(r#"{"op": "ping"}"#));
    let (mut result, mut undone) = (ptr::null(), ptr::null());
    let (mut answer, mut state) = (ptr::null(), ptr::null());
    unsafe {
        zy_engine_rank(handle.eng, keys.as_ptr(), ptr::null(), &mut result);
        zy_engine_commit(handle.eng, word.as_ptr(), ptr::null());
        assert_eq!(zy_engine_undo(handle.eng, &mut undone), ZY_OK);
        zy_engine_request_json(handle.eng, ping.as_ptr(), &mut answer);
        zy_engine_state_json(handle.eng, &mut state);
        assert_eq!(text(*(*result).candidates), "明天");
        assert_eq!(text(undone), "明天");
        assert_eq!(text(answer), r#"{"ok":true}"#);
        assert!(text(state).contains("last_costs"));
        assert_eq!(zy_engine_undo(handle.eng, &mut undone), ZY_OK);
        assert!(undone.is_null(), "nothing was left to undo");
    }
}

/// The front end sends some keys through the functions, others as requests.
#[test]
fn functions_and_requests_share_the_context() {
    let handle = create("c_context");
    let before = c("用 Rust 寫");
    unsafe {
        zy_engine_observe_context(handle.eng, before.as_ptr(), -1);
        zy_engine_set_context(handle.eng, before.as_ptr(), ptr::null(), -1, -1);
        for _ in 0..3 {
            request(
                handle.eng,
                r#"{"op": "rank", "symbols": "ㄇ", "context": "用 Rust 寫"}"#,
            );
            zy_engine_observe_context(handle.eng, before.as_ptr(), -1);
            zy_engine_set_context(handle.eng, before.as_ptr(), ptr::null(), -1, -1);
        }
        let state = (*handle.eng).engine.state();
        assert_eq!(state["counts"]["english"], json!({"rust": {"Rust": 1}}));
        assert_eq!(state["context"], "用 Rust 寫");
    }
}

/// Deleting keys are news once: with the same text again, they say nothing.
#[test]
fn deleted_counts_alike_in_functions_and_requests() {
    let (before, word) = (c("我們"), c("明天"));
    let by_function = |eng, deleted| unsafe {
        zy_engine_set_context(eng, before.as_ptr(), ptr::null(), deleted, -1);
    };
    let by_request = |eng, deleted: i32| {
        let json = json!({"op": "rank", "context": "我們", "deleted": deleted});
        assert_eq!(request(eng, &json.to_string()).0, ZY_OK);
    };
    let ways: [(&str, &dyn Fn(*mut ZyEngine, i32)); 2] =
        [("function", &by_function), ("request", &by_request)];
    for (way, tell) in ways {
        for (told, context) in [(&[0, 2][..], "我們明天"), (&[2], "我們")] {
            let handle = create(&format!("c_deleted_{way}_{}", told.len()));
            tell(handle.eng, -1);
            unsafe { zy_engine_commit(handle.eng, word.as_ptr(), ptr::null()) };
            for &deleted in told {
                tell(handle.eng, deleted);
            }
            let state = unsafe { (*handle.eng).engine.state() };
            assert_eq!(state["context"], context, "{way} {told:?}");
        }
    }
}

#[test]
fn a_bad_ngram_leaves_the_engine_working() {
    let handle = create("c_bad_ngram");
    let path = handle._folder.0.join("bad.zyng");
    fs::write(&path, "ZYNG0001 but no more").unwrap();
    let path = c(path.to_str().unwrap());
    assert_eq!(
        unsafe { zy_engine_attach_ngram(handle.eng, path.as_ptr()) },
        ZY_ERR_IO
    );
    assert_eq!(rank(handle.eng, "ㄇㄊ", None).1[0], "明天");
}

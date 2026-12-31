//! Zero-Python native M1 macOS backend benchmark (CPU vs Metal with real ZYPLE001 PLE).
//!
//! Matches RFC section 4.2, 4.3, and Appendix methodology:
//! - Measures `task_info(TASK_VM_INFO)` `phys_footprint` + `resident_size` (RSS) +
//!   `proc_pid_rusage` lifetime peak `ri_lifetime_max_phys_footprint`.
//! - Feeds a 128-token Traditional Chinese context into sequence 0.
//! - Evaluates 1, 8, 16, and 64 tree nodes WITH real interleaved-row `ZYPLE001` PLE enabled:
//!   * Typing-paced latency (150 ms sleep between evaluations, 20 runs, drop first 4, 3 rounds)
//!   * Burst latency (3 ms sleep, 40 runs)
//!   * Memory footprint at start, after load, after 128-token context, across 1/8/16/64 nodes,
//!     and after `trim(TrimLevel::Aggressive)` (`madvise(MADV_DONTNEED)`).

use std::env;
use std::path::PathBuf;
use std::thread;
use std::time::{Duration, Instant};

use zhiyin_lm::backend::{
    BackendConfig, BackendMode, EvalBase, LlamaBackend, LmBackend, TreeNode, TrimLevel,
};
use zhiyin_lm::metrics::current_memory_snapshot;
use zhiyin_lm::tokenizer::BpeTokenizer;

const SAMPLE_CONTEXT: &str = concat!(
    "今天在公司開完產品設計會議之後，我們討論了輸入法在 macOS 與 iOS 平台上的原生執行期架構，",
    "希望能完全移除 Python 依賴與背景服務行程，讓每一次按鍵的候選詞排序都在單一行程內完成，",
    "同時把記憶體足跡控制在行動裝置可接受的範圍內。除了語言模型本身的主幹權重之外，",
    "我們也重新設計了 Layer-0 PLE 雜湊表的列內交錯排列格式，讓每次查詢只觸發大約一半的頁面錯誤，",
    "並且在閒置或收到記憶體警告時透過 madvise 釋放乾淨頁面，確保使用者長時間打字依然流暢穩定，",
    "不會因為記憶體峰值過高而被系統中止鍵盤擴充功能。接著我們會測試不同節點數量的樹狀注意力延遲。"
);

fn usage() {
    eprintln!(
        "Usage: zhiyin-lm-bench --model <gguf> --ple <zyple> --tokenizer <tokenizer.json> \\\n\
         \t--mode <cpu|metal> [--llama-lib <libllama.dylib>] [--n-ctx 512] [--threads 4] \\\n\
         \t[--rounds 3] [--runs 20] [--warmup 4] [--sleep-ms 150] [--json]"
    );
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

/// Build a realistic prefix trie of `n_nodes` nodes using top candidate token IDs from `lp0`.
/// Structure: fan-out roots with depth-2 and depth-3 branches matching IME candidate tries.
fn build_realistic_tree(lp0: &[f32], n_nodes: usize) -> Vec<TreeNode> {
    let mut ranked: Vec<(usize, f32)> = lp0.iter().copied().enumerate().collect();
    ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    let top_toks: Vec<u32> = ranked.iter().take(128).map(|&(id, _)| id as u32).collect();

    let mut nodes = Vec::with_capacity(n_nodes);
    if n_nodes == 1 {
        nodes.push(TreeNode {
            token: top_toks[0],
            parent: None,
        });
        return nodes;
    }

    // Create ~half roots and ~half depth-2/3 children to mimic real IME candidate tries.
    let n_roots = (n_nodes / 2).max(1).min(top_toks.len());
    for r in 0..n_roots {
        nodes.push(TreeNode {
            token: top_toks[r],
            parent: None,
        });
    }
    let mut tok_cursor = n_roots;
    let mut parent_cursor = 0usize;
    while nodes.len() < n_nodes {
        let tok = top_toks[tok_cursor % top_toks.len()];
        nodes.push(TreeNode {
            token: tok,
            parent: Some(parent_cursor % nodes.len()),
        });
        tok_cursor += 1;
        parent_cursor += 1;
    }
    nodes
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut model_path: Option<PathBuf> = None;
    let mut ple_path: Option<PathBuf> = None;
    let mut tok_path: Option<PathBuf> = None;
    let mut llama_lib: Option<PathBuf> = None;
    let mut mode = BackendMode::Cpu;
    let mut n_ctx: usize = 256;
    let mut max_seq: usize = 65;
    let mut n_threads: usize = 4;
    let mut rounds: usize = 3;
    let mut runs: usize = 20;
    let mut warmup: usize = 4;
    let mut sleep_ms: u64 = 150;
    let mut json_out = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                model_path = args.get(i).map(PathBuf::from);
            }
            "--ple" => {
                i += 1;
                ple_path = args.get(i).map(PathBuf::from);
            }
            "--tokenizer" => {
                i += 1;
                tok_path = args.get(i).map(PathBuf::from);
            }
            "--llama-lib" => {
                i += 1;
                llama_lib = args.get(i).map(PathBuf::from);
            }
            "--mode" => {
                i += 1;
                mode = match args.get(i).map(|s| s.as_str()) {
                    Some("cpu") => BackendMode::Cpu,
                    Some("metal") => BackendMode::Metal,
                    _ => {
                        usage();
                        std::process::exit(2);
                    }
                };
            }
            "--n-ctx" => {
                i += 1;
                n_ctx = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(256);
            }
            "--max-seq" => {
                i += 1;
                max_seq = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(65);
            }
            "--threads" => {
                i += 1;
                n_threads = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(4);
            }
            "--rounds" => {
                i += 1;
                rounds = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(3);
            }
            "--runs" => {
                i += 1;
                runs = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(20);
            }
            "--warmup" => {
                i += 1;
                warmup = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(4);
            }
            "--sleep-ms" => {
                i += 1;
                sleep_ms = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(150);
            }
            "--json" => {
                json_out = true;
            }
            "-h" | "--help" => {
                usage();
                return;
            }
            other => {
                eprintln!("Unknown argument: {}", other);
                usage();
                std::process::exit(2);
            }
        }
        i += 1;
    }

    let (Some(model_path), Some(tok_path)) = (model_path, tok_path) else {
        usage();
        std::process::exit(2);
    };

    let mem_start = current_memory_snapshot();

    let t_load = Instant::now();
    let tok = BpeTokenizer::from_file(&tok_path).expect("failed to load tokenizer.json");
    let mut cfg = BackendConfig::new(&model_path, mode);
    cfg.ple_path = ple_path.clone();
    cfg.llama_lib_path = llama_lib;
    cfg.n_ctx = n_ctx;
    cfg.max_seq = max_seq;
    cfg.n_batch = max_seq;
    cfg.n_threads = n_threads;
    let mut backend = LlamaBackend::open(cfg).expect("failed to open LlamaBackend");
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let mem_loaded = current_memory_snapshot();

    // Prepare exact 128-token context (EOS sink + 127 real Traditional Chinese tokens).
    let mut ctx_tokens = Vec::with_capacity(128);
    if let Some(eos) = tok.eos_token_id().or_else(|| backend.eos_token_id()) {
        ctx_tokens.push(eos);
    }
    let body_toks = tok.encode(SAMPLE_CONTEXT);
    while ctx_tokens.len() < 128 {
        for &t in &body_toks {
            if ctx_tokens.len() >= 128 {
                break;
            }
            ctx_tokens.push(t);
        }
    }

    let t_ctx = Instant::now();
    backend.reset(&ctx_tokens).expect("reset(128 tokens) failed");
    let ctx_ms = t_ctx.elapsed().as_secs_f64() * 1000.0;
    let mem_ctx = current_memory_snapshot();

    let lp0 = backend.last_lp().expect("missing last_lp").to_vec();
    let all_counts = [1usize, 8, 16, 64];
    let node_counts: Vec<usize> = all_counts
        .into_iter()
        .filter(|&nc| nc <= max_seq.saturating_sub(1))
        .collect();

    // Measure memory footprint across 1/8/16/64 nodes (burst 60 runs @ 3 ms, ascending).
    let mut mem_by_nodes = Vec::new();
    let mut burst_p50_by_nodes = Vec::new();
    for &nc in &node_counts {
        let tree = build_realistic_tree(&lp0, nc);
        let mut times = Vec::with_capacity(60);
        for _ in 0..60 {
            let t0 = Instant::now();
            let _ = backend
                .eval_tree(&tree, EvalBase::Current)
                .expect("eval_tree burst failed");
            times.push(t0.elapsed().as_secs_f64() * 1000.0);
            thread::sleep(Duration::from_millis(3));
        }
        times.sort_by(|a, b| a.total_cmp(b));
        burst_p50_by_nodes.push((nc, percentile(&times[4..], 0.50)));
        mem_by_nodes.push((nc, current_memory_snapshot()));
    }

    // Measure typing-paced latency: 3 rounds x 20 runs (drop first 4), 150 ms sleep between evals.
    let mut paced_by_nodes = Vec::new();
    for &nc in &node_counts {
        let tree = build_realistic_tree(&lp0, nc);
        let mut round_p50s = Vec::with_capacity(rounds);
        let mut round_p95s = Vec::with_capacity(rounds);
        for _ in 0..rounds {
            let mut times = Vec::with_capacity(runs);
            for _ in 0..runs {
                let t0 = Instant::now();
                let _ = backend
                    .eval_tree(&tree, EvalBase::Current)
                    .expect("eval_tree paced failed");
                times.push(t0.elapsed().as_secs_f64() * 1000.0);
                if sleep_ms > 0 {
                    thread::sleep(Duration::from_millis(sleep_ms));
                }
            }
            let valid = if times.len() > warmup {
                &mut times[warmup..]
            } else {
                &mut times[..]
            };
            valid.sort_by(|a, b| a.total_cmp(b));
            round_p50s.push(percentile(valid, 0.50));
            round_p95s.push(percentile(valid, 0.95));
        }
        round_p50s.sort_by(|a, b| a.total_cmp(b));
        round_p95s.sort_by(|a, b| a.total_cmp(b));
        paced_by_nodes.push((
            nc,
            percentile(&round_p50s, 0.50),
            percentile(&round_p95s, 0.50),
        ));
    }

    // Also measure Prev-base (BPE_TOKEN_HEALING) 16-node latency.
    let tree16 = build_realistic_tree(&lp0, 16);
    let mut prev_times = Vec::with_capacity(20);
    for _ in 0..20 {
        let t0 = Instant::now();
        let _ = backend
            .eval_tree(&tree16, EvalBase::Prev)
            .expect("eval_tree(Prev) failed");
        prev_times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    prev_times.sort_by(|a, b| a.total_cmp(b));
    let prev16_p50 = percentile(&prev_times[4..], 0.50);

    // Measure memory before and after trim(Aggressive).
    let mem_before_trim = current_memory_snapshot();
    backend.trim(TrimLevel::Aggressive);
    let mem_after_trim = current_memory_snapshot();

    let mode_str = match mode {
        BackendMode::Cpu => "cpu",
        BackendMode::Metal => "metal",
    };

    if json_out {
        println!("{{");
        println!("  \"mode\": \"{}\",", mode_str);
        println!("  \"ple_enabled\": {},", ple_path.is_some());
        println!("  \"n_ctx\": {},", n_ctx);
        println!("  \"n_threads\": {},", n_threads);
        println!("  \"load_ms\": {:.2},", load_ms);
        println!("  \"ctx128_ms\": {:.2},", ctx_ms);
        println!("  \"mem_start_mib\": {:.2},", mem_start.phys_footprint_mib());
        println!("  \"mem_loaded_mib\": {:.2},", mem_loaded.phys_footprint_mib());
        println!("  \"mem_ctx128_mib\": {:.2},", mem_ctx.phys_footprint_mib());
        println!("  \"mem_before_trim_fp_mib\": {:.2},", mem_before_trim.phys_footprint_mib());
        println!("  \"mem_before_trim_rss_mib\": {:.2},", mem_before_trim.resident_size_mib());
        println!("  \"mem_after_trim_fp_mib\": {:.2},", mem_after_trim.phys_footprint_mib());
        println!("  \"mem_after_trim_rss_mib\": {:.2},", mem_after_trim.resident_size_mib());
        println!("  \"mem_peak_fp_mib\": {:.2},", mem_after_trim.peak_phys_footprint_mib());
        println!("  \"prev16_p50_ms\": {:.3},", prev16_p50);
        println!("  \"nodes\": [");
        for idx in 0..node_counts.len() {
            let (nc, p50, p95) = paced_by_nodes[idx];
            let (_, bp50) = burst_p50_by_nodes[idx];
            let (_, m) = mem_by_nodes[idx];
            let comma = if idx + 1 < node_counts.len() { "," } else { "" };
            println!(
                "    {{\"nodes\": {}, \"paced_p50_ms\": {:.3}, \"paced_p95_ms\": {:.3}, \"burst_p50_ms\": {:.3}, \"phys_fp_mib\": {:.2}, \"rss_mib\": {:.2}, \"peak_fp_mib\": {:.2}}}{}",
                nc,
                p50,
                p95,
                bp50,
                m.phys_footprint_mib(),
                m.resident_size_mib(),
                m.peak_phys_footprint_mib(),
                comma
            );
        }
        println!("  ]");
        println!("}}");
    } else {
        println!(
            "=== zhiyin-lm-bench mode={} ple={} n_ctx={} threads={} ===",
            mode_str,
            ple_path.is_some(),
            n_ctx,
            n_threads
        );
        println!(
            "load={:.1}ms ctx128={:.1}ms | fp: start={:.2}MiB loaded={:.2}MiB ctx128={:.2}MiB peak={:.2}MiB",
            load_ms,
            ctx_ms,
            mem_start.phys_footprint_mib(),
            mem_loaded.phys_footprint_mib(),
            mem_ctx.phys_footprint_mib(),
            mem_after_trim.peak_phys_footprint_mib()
        );
        println!(
            "trim(Aggressive): fp {:.2} -> {:.2} MiB | RSS {:.2} -> {:.2} MiB",
            mem_before_trim.phys_footprint_mib(),
            mem_after_trim.phys_footprint_mib(),
            mem_before_trim.resident_size_mib(),
            mem_after_trim.resident_size_mib()
        );
        println!("nodes | paced p50 (ms) | paced p95 (ms) | burst p50 (ms) | phys_fp (MiB) | RSS (MiB)");
        for idx in 0..node_counts.len() {
            let (nc, p50, p95) = paced_by_nodes[idx];
            let (_, bp50) = burst_p50_by_nodes[idx];
            let (_, m) = mem_by_nodes[idx];
            println!(
                "{:5} | {:14.3} | {:14.3} | {:14.3} | {:13.2} | {:9.2}",
                nc,
                p50,
                p95,
                bp50,
                m.phys_footprint_mib(),
                m.resident_size_mib()
            );
        }
        println!("prev-base (BPE_TOKEN_HEALING) 16-node p50: {:.3} ms", prev16_p50);
    }
}

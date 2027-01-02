//! All ranking and engine tuning constants, matching `zhiyin/engine/tuning.py` 1-for-1.

use std::collections::HashMap;
use std::env;

use serde_json::Value;

fn env_f64(name: &str, default: f64) -> f64 {
    env::var(name)
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(default)
}

/// Canonical variant classes matching `tuning.VARIANT_CLASSES`.
pub const VARIANT_CLASSES: &[&str] = &[
    "板闆", "于於", "里裡裏", "周週賙", "臟髒", "后後", "只隻祇", "面麵", "干乾幹", "台臺檯颱",
    "占佔", "布佈", "制製", "准準", "系係繫", "松鬆", "游遊", "云雲", "發髮", "余餘", "向嚮",
    "志誌", "谷穀", "丑醜", "斗鬥", "范範", "划劃", "回迴", "伙夥", "几幾", "姜薑", "借藉",
    "克剋", "困睏", "霉黴", "蒙矇濛懞", "辟闢", "朴樸", "舍捨", "涂塗", "團糰", "喂餵", "咸鹹",
    "須鬚", "郁鬱", "御禦", "愿願", "岳嶽", "折摺", "征徵", "症癥", "致緻", "朱硃", "筑築",
    "鐘鍾", "表錶", "采採", "升昇陞", "托託", "卷捲", "杯盃", "注註", "仆僕", "曲麴", "家傢",
    "彩綵", "沖衝", "丰豐", "刮颳", "胡鬍", "匯彙", "獲穫", "飢饑", "盡儘", "歷曆", "簾帘",
    "了瞭", "彌瀰", "蔑衊", "千韆", "秋鞦", "确確", "灑洒", "體体", "萬万", "嘗嚐", "煙菸",
    "跡蹟", "污汙", "欲慾", "佑祐", "贊讚", "扎紮",
];

/// Standalone character readings matching `tuning.STANDALONE_READINGS`.
pub const STANDALONE_READINGS: &[(&str, &[&str])] = &[
    ("呢", &["ㄋㄜ˙"]),
    ("麼", &["ㄇㄜ˙"]),
    ("了", &["ㄌㄜ˙"]),
    ("著", &["ㄓㄜ˙"]),
    ("的", &["ㄉㄜ˙"]),
    ("嗎", &["ㄇㄚ˙"]),
    ("吧", &["ㄅㄚ˙"]),
    ("啊", &["ㄚ˙"]),
    ("喔", &["ㄛˉ"]),
    ("爪", &["ㄓㄨㄚˇ"]),
    ("得", &["ㄉㄜ˙"]),
    ("啦", &["ㄌㄚ˙"]),
    ("嘛", &["ㄇㄚ˙"]),
    ("哦", &["ㄛˊ"]),
    ("和", &["ㄏㄜˊ", "ㄏㄢˋ"]),
    ("誰", &["ㄕㄟˊ", "ㄕㄨㄟˊ"]),
    ("那", &["ㄋㄚˋ"]),
    ("哪", &["ㄋㄚˇ"]),
];

/// Map a character to its canonical representative in `VARIANT_CLASSES`.
pub fn build_variant_canonical() -> HashMap<char, char> {
    let mut map = HashMap::new();
    for &cls in VARIANT_CLASSES {
        let mut chars = cls.chars();
        if let Some(first) = chars.next() {
            for ch in chars {
                map.insert(ch, first);
            }
        }
    }
    map
}

/// Canonicalize a string by replacing variant characters with their class head.
pub fn variant_canonical(s: &str, table: &HashMap<char, char>) -> String {
    s.chars()
        .map(|c| table.get(&c).copied().unwrap_or(c))
        .collect()
}

/// Runtime-configurable copy of every constant in `zhiyin/engine/tuning.py`.
#[derive(Debug, Clone)]
pub struct Tuning {
    // Lexicon
    pub modern_weight: f64,
    pub domain_weight: f64,
    pub pack_bonus: f64,
    pub custom_bonus: f64,
    pub custom_count: i64,
    pub custom_page: usize,
    pub custom_page_slots: usize,
    pub custom_max_chars: usize,
    pub custom_readings: usize,
    pub phrase_readings: usize,

    // LM
    pub quantize_bits: Option<usize>,
    pub mlx_cache_mb: usize,
    pub exact_top: Option<usize>,
    pub prefix_budget: Option<usize>,
    pub precompute_prefixes: usize,
    pub priority_count_weight: f64,
    pub commit_weight: f64,
    pub commit_top: usize,

    // Joining
    pub lm_beam: usize,
    pub lm_keep: usize,
    pub lm_beam_abbreviated: Option<usize>,
    pub lm_keep_abbreviated: Option<usize>,
    pub lm_beam_first_symbol: Option<usize>,
    pub lm_keep_first_symbol: Option<usize>,
    pub lm_splits: usize,
    pub lm_min_groups: usize,
    pub lm_max_abbreviated_groups: usize,
    pub lm_char_share: f64,
    pub lm_reading_share: f64,
    pub dag_whole_syllable: bool,
    pub dag_but_last: bool,
    pub dag_beam: usize,
    pub dag_keep: usize,
    pub dag_reading_prior_weight: f64,
    pub dag_ngram_weight: f64,
    pub dag_char_bonus: f64,
    pub full_char_bonus: f64,

    // Other candidates
    pub swap_cost: i32,
    pub swap_rescue_penalty: f64,
    pub swap_rescue_gate_occ: i64,
    pub swap_rescue_max_cands: usize,
    pub swap_max_reorders: usize,
    pub fuzzy_penalty: f64,
    pub fuzzy_min_occ: i64,
    pub fuzzy_gate_occ: i64,
    pub fuzzy_max_cands: usize,
    pub fuzzy_personal_weight: i64,
    pub boost_ttl: f64,
    pub boost_max_words: usize,
    pub boost_bonus: f64,
    pub boost_common_occ: i64,
    pub english_fallback: bool,
    pub mixed_code_switching: bool,
    pub english_max_len: usize,
    pub english_min_count: usize,
    pub seen_limit: usize,
    pub english_limit: usize,
    pub occurrence_prefix: usize,

    // User choices & context
    pub mixture_weights: (f64, f64, f64),
    pub recent_words: usize,
    pub recent_weight: f64,
    pub screen_chars: usize,
    pub screen_weight: f64,
    pub screen_min_words: usize,
    pub screen_ttl: f64,
    pub pick_bonus: f64,
    pub pick_min_symbols: usize,
    pub correction_max_words: usize,
    pub correction_seconds: f64,
    pub max_context_chars: usize,
    pub client_context_chars: usize,
    pub context_overlap_min: usize,
    pub typed_memory: usize,

    // N-gram fusion
    pub ngram_weight: f64,
    pub ngram_weight_no_ctx: f64,
    pub ngram_nbest: usize,
    pub ngram_beam: usize,
    pub ngram_per_syllable: usize,
    pub but_last_nbest: usize,
    pub but_last_min_chars: usize,
    pub but_last_per_first: usize,
    pub prefix_lattice: bool,
    pub prefix_nbest: usize,
    pub prefix_nbest_spelled: usize,
    pub prefix_beam: usize,
    pub prefix_per_whole: usize,
    pub prefix_per_first: usize,
    pub lattice_standalone_readings: bool,

    // Typing model
    pub typed_in_full: f64,
    pub typed_but_last: f64,
    pub typed_mostly_full: f64,
    pub mostly_full_whole: f64,
    pub mostly_full_first: f64,
    pub mostly_full_part: f64,
    pub char_whole: f64,
    pub char_part: f64,
    pub reading_prior_weight: f64,
    pub reading_prior_floor: f64,
    pub reading_prior_smoothing: f64,
    pub alignment_prior_weight: f64,
    pub alignment_memo_limit: usize,
    pub standalone_other_share: f64,

    // Variant spellings
    pub variant_ngram_weight: f64,

    // Right context
    pub right_context_chars: usize,
    pub right_ngram_weight: f64,
    pub right_ngram_chars: usize,
    pub right_lm_top: usize,
    pub right_lm_weight: f64,
    pub right_lm_chars: usize,

    // v0.3 ranker & polish
    pub v03_ranking: bool,
    pub v03_rerank_top: usize,
    pub v03_lgbm_weight: f64,
    pub v03_uni_cold_bonus: f64,
    pub pronoun_prefer_default: bool,
    pub pronoun_default_nats: f64,
    pub single_char_polish: bool,
    pub single_char_lm_weight: f64,
    pub single_char_occ_weight: f64,
    pub single_char_keys_weight: f64,
    pub homophone_polish: bool,
    pub homophone_polish_min_chars: usize,
    pub homophone_polish_pos: usize,
    pub homophone_polish_per_pos: usize,
    pub homophone_polish_margin: f64,

    // v0.7.0 upgrades
    pub bpe_token_healing: bool,
    pub context_english_boost: bool,
    pub surprise_typo_rescue: bool,
    pub surprise_fuzzy_threshold: f64,
    pub fuzzy_surprise_penalty: f64,
    pub exact_syllable_prior: bool,
    pub mixed_tone_part_penalty: f64,
    pub mixed_tone_first_penalty: f64,

    // Screen text into LM KV cache for empty-box replies (with safeguards)
    pub screen_lm_chars: usize,
    pub screen_lm_min_cjk: usize,
    pub screen_lm_min_cjk_ratio: f64,
}

impl Default for Tuning {
    fn default() -> Self {
        Self {
            modern_weight: env_f64("ZHIYIN_MODERN_WEIGHT", 1.0),
            domain_weight: env_f64("ZHIYIN_DOMAIN_WEIGHT", 1.0),
            pack_bonus: env_f64("ZHIYIN_PACK_BONUS", 5.0),
            custom_bonus: env_f64("ZHIYIN_CUSTOM_BONUS", 4.0),
            custom_count: 2000,
            custom_page: 4,
            custom_page_slots: 2,
            custom_max_chars: 20,
            custom_readings: 8,
            phrase_readings: 16,

            quantize_bits: Some(8),
            mlx_cache_mb: 64,
            exact_top: Some(9),
            prefix_budget: Some(12),
            precompute_prefixes: 32,
            priority_count_weight: 0.30,
            commit_weight: 0.35,
            commit_top: 8,

            lm_beam: 8,
            lm_keep: 8,
            lm_beam_abbreviated: None,
            lm_keep_abbreviated: None,
            lm_beam_first_symbol: Some(16),
            lm_keep_first_symbol: Some(16),
            lm_splits: 2,
            lm_min_groups: 3,
            lm_max_abbreviated_groups: 6,
            lm_char_share: 0.0005,
            lm_reading_share: 0.005,
            dag_whole_syllable: true,
            dag_but_last: true,
            dag_beam: 8,
            dag_keep: 10,
            dag_reading_prior_weight: 1.0,
            dag_ngram_weight: 0.15,
            dag_char_bonus: 0.50,
            full_char_bonus: 0.50,

            swap_cost: 1,
            swap_rescue_penalty: 4.0,
            swap_rescue_gate_occ: 200,
            swap_rescue_max_cands: 16,
            swap_max_reorders: 3,
            fuzzy_penalty: 4.0,
            fuzzy_min_occ: 10,
            fuzzy_gate_occ: 50,
            fuzzy_max_cands: 15,
            fuzzy_personal_weight: 100,
            boost_ttl: 600.0,
            boost_max_words: 64,
            boost_bonus: 8.0,
            boost_common_occ: 2_000,
            english_fallback: true,
            mixed_code_switching: true,
            english_max_len: 20,
            english_min_count: 2,
            seen_limit: 5000,
            english_limit: 3000,
            occurrence_prefix: 16,

            mixture_weights: (0.6, 0.15, 0.25),
            recent_words: 400,
            recent_weight: 0.05,
            screen_chars: 1400,
            screen_weight: 0.05,
            screen_min_words: 50,
            screen_ttl: 600.0,
            pick_bonus: 3.0,
            pick_min_symbols: 3,
            correction_max_words: 2,
            correction_seconds: 30.0,
            max_context_chars: 400,
            client_context_chars: 200,
            context_overlap_min: 8,
            typed_memory: 20,

            ngram_weight: 0.15,
            ngram_weight_no_ctx: 0.22,
            ngram_nbest: 12,
            ngram_beam: 20,
            ngram_per_syllable: 40,
            but_last_nbest: 30,
            but_last_min_chars: 3,
            but_last_per_first: 300,
            prefix_lattice: true,
            prefix_nbest: 20,
            prefix_nbest_spelled: 8,
            prefix_beam: 100,
            prefix_per_whole: 40,
            prefix_per_first: 100,
            lattice_standalone_readings: true,

            typed_in_full: 0.45,
            typed_but_last: 0.45,
            typed_mostly_full: 0.04,
            mostly_full_whole: 0.85,
            mostly_full_first: 0.12,
            mostly_full_part: 0.03,
            char_whole: 0.10,
            char_part: 0.05,
            reading_prior_weight: 1.0,
            reading_prior_floor: -7.0,
            reading_prior_smoothing: 1e-3,
            alignment_prior_weight: 0.3,
            alignment_memo_limit: 50_000,
            standalone_other_share: 0.02,

            variant_ngram_weight: 1.0,

            right_context_chars: 6,
            right_ngram_weight: 0.6,
            right_ngram_chars: 2,
            right_lm_top: 8,
            right_lm_weight: 1.0,
            right_lm_chars: 4,

            v03_ranking: true,
            v03_rerank_top: 8,
            v03_lgbm_weight: 0.08,
            v03_uni_cold_bonus: 1.70,
            pronoun_prefer_default: true,
            pronoun_default_nats: 0.35,
            single_char_polish: true,
            single_char_lm_weight: 0.20,
            single_char_occ_weight: 0.80,
            single_char_keys_weight: 1.15,
            homophone_polish: true,
            homophone_polish_min_chars: 6,
            homophone_polish_pos: 5,
            homophone_polish_per_pos: 3,
            homophone_polish_margin: 0.8,

            bpe_token_healing: true,
            context_english_boost: true,
            surprise_typo_rescue: true,
            surprise_fuzzy_threshold: -5.8,
            fuzzy_surprise_penalty: 5.5,
            exact_syllable_prior: true,
            mixed_tone_part_penalty: 1.2,
            mixed_tone_first_penalty: 0.7,

            screen_lm_chars: 200,
            screen_lm_min_cjk: 8,
            screen_lm_min_cjk_ratio: 0.25,
        }
    }
}

fn parse_finite_f64(key: &str, val: &Value) -> Result<f64, String> {
    let n = val
        .as_f64()
        .ok_or_else(|| format!("tuning override `{key}` must be a finite number"))?;
    if !n.is_finite() {
        return Err(format!("tuning override `{key}` must be finite"));
    }
    Ok(n)
}

fn parse_usize(key: &str, val: &Value) -> Result<usize, String> {
    let n = val
        .as_u64()
        .ok_or_else(|| format!("tuning override `{key}` must be a non-negative integer"))?;
    usize::try_from(n).map_err(|_| format!("tuning override `{key}` out of usize range"))
}

fn parse_opt_usize(key: &str, val: &Value) -> Result<Option<usize>, String> {
    if val.is_null() {
        Ok(None)
    } else {
        parse_usize(key, val).map(Some)
    }
}

fn parse_i64(key: &str, val: &Value) -> Result<i64, String> {
    val.as_i64()
        .ok_or_else(|| format!("tuning override `{key}` must be an integer"))
}

fn parse_i32(key: &str, val: &Value) -> Result<i32, String> {
    let n = parse_i64(key, val)?;
    i32::try_from(n).map_err(|_| format!("tuning override `{key}` out of i32 range"))
}

fn parse_bool(key: &str, val: &Value) -> Result<bool, String> {
    val.as_bool()
        .ok_or_else(|| format!("tuning override `{key}` must be a boolean"))
}

fn parse_strings(key: &str, val: &Value) -> Result<Vec<String>, String> {
    serde_json::from_value(val.clone())
        .map_err(|_| format!("tuning override `{key}` must be an array of strings"))
}

fn parse_weights(key: &str, val: &Value) -> Result<(f64, f64, f64), String> {
    let arr = val
        .as_array()
        .ok_or_else(|| format!("tuning override `{key}` must be a 3-element array of numbers"))?;
    if arr.len() != 3 {
        return Err(format!(
            "tuning override `{key}` must have exactly 3 elements, got {}",
            arr.len()
        ));
    }
    Ok((
        parse_finite_f64(key, &arr[0])?,
        parse_finite_f64(key, &arr[1])?,
        parse_finite_f64(key, &arr[2])?,
    ))
}

impl Tuning {
    fn apply_const_entry(&mut self, raw_key: &str, val: &Value) -> Result<(), String> {
        let key = raw_key.to_ascii_lowercase();
        match key.as_str() {
            // Lexicon
            "modern_weight" => self.modern_weight = parse_finite_f64(raw_key, val)?,
            "domain_weight" => self.domain_weight = parse_finite_f64(raw_key, val)?,
            "pack_bonus" => self.pack_bonus = parse_finite_f64(raw_key, val)?,
            "custom_bonus" => self.custom_bonus = parse_finite_f64(raw_key, val)?,
            "custom_count" => self.custom_count = parse_i64(raw_key, val)?,
            "custom_page" => self.custom_page = parse_usize(raw_key, val)?,
            "custom_page_slots" => self.custom_page_slots = parse_usize(raw_key, val)?,
            "custom_max_chars" => self.custom_max_chars = parse_usize(raw_key, val)?,
            "custom_readings" => self.custom_readings = parse_usize(raw_key, val)?,
            "phrase_readings" => self.phrase_readings = parse_usize(raw_key, val)?,

            // LM
            "quantize_bits" => self.quantize_bits = parse_opt_usize(raw_key, val)?,
            "mlx_cache_mb" => self.mlx_cache_mb = parse_usize(raw_key, val)?,
            "exact_top" => self.exact_top = parse_opt_usize(raw_key, val)?,
            "prefix_budget" => self.prefix_budget = parse_opt_usize(raw_key, val)?,
            "precompute_prefixes" => self.precompute_prefixes = parse_usize(raw_key, val)?,
            "priority_count_weight" => self.priority_count_weight = parse_finite_f64(raw_key, val)?,
            "commit_weight" => self.commit_weight = parse_finite_f64(raw_key, val)?,
            "commit_top" => self.commit_top = parse_usize(raw_key, val)?,

            // Joining
            "lm_beam" => self.lm_beam = parse_usize(raw_key, val)?,
            "lm_keep" => self.lm_keep = parse_usize(raw_key, val)?,
            "lm_beam_abbreviated" => self.lm_beam_abbreviated = parse_opt_usize(raw_key, val)?,
            "lm_keep_abbreviated" => self.lm_keep_abbreviated = parse_opt_usize(raw_key, val)?,
            "lm_beam_first_symbol" => {
                self.lm_beam_first_symbol = parse_opt_usize(raw_key, val)?;
            }
            "lm_keep_first_symbol" => {
                self.lm_keep_first_symbol = parse_opt_usize(raw_key, val)?;
            }
            "lm_splits" => self.lm_splits = parse_usize(raw_key, val)?,
            "lm_min_groups" => self.lm_min_groups = parse_usize(raw_key, val)?,
            "lm_max_abbreviated_groups" => {
                self.lm_max_abbreviated_groups = parse_usize(raw_key, val)?;
            }
            "lm_char_share" => self.lm_char_share = parse_finite_f64(raw_key, val)?,
            "lm_reading_share" => self.lm_reading_share = parse_finite_f64(raw_key, val)?,
            "dag_whole_syllable" => self.dag_whole_syllable = parse_bool(raw_key, val)?,
            "dag_but_last" => self.dag_but_last = parse_bool(raw_key, val)?,
            "dag_beam" => self.dag_beam = parse_usize(raw_key, val)?,
            "dag_keep" => self.dag_keep = parse_usize(raw_key, val)?,
            "dag_reading_prior_weight" => {
                self.dag_reading_prior_weight = parse_finite_f64(raw_key, val)?;
            }
            "dag_ngram_weight" => self.dag_ngram_weight = parse_finite_f64(raw_key, val)?,
            "dag_char_bonus" => self.dag_char_bonus = parse_finite_f64(raw_key, val)?,
            "full_char_bonus" => self.full_char_bonus = parse_finite_f64(raw_key, val)?,

            // Other candidates
            "swap_cost" => self.swap_cost = parse_i32(raw_key, val)?,
            "swap_rescue_penalty" => self.swap_rescue_penalty = parse_finite_f64(raw_key, val)?,
            "swap_rescue_gate_occ" => self.swap_rescue_gate_occ = parse_i64(raw_key, val)?,
            "swap_rescue_max_cands" => self.swap_rescue_max_cands = parse_usize(raw_key, val)?,
            "swap_max_reorders" => self.swap_max_reorders = parse_usize(raw_key, val)?,
            "fuzzy_penalty" => self.fuzzy_penalty = parse_finite_f64(raw_key, val)?,
            "fuzzy_min_occ" => self.fuzzy_min_occ = parse_i64(raw_key, val)?,
            "fuzzy_gate_occ" => self.fuzzy_gate_occ = parse_i64(raw_key, val)?,
            "fuzzy_max_cands" => self.fuzzy_max_cands = parse_usize(raw_key, val)?,
            "fuzzy_personal_weight" => self.fuzzy_personal_weight = parse_i64(raw_key, val)?,
            "boost_ttl" => self.boost_ttl = parse_finite_f64(raw_key, val)?,
            "boost_max_words" => self.boost_max_words = parse_usize(raw_key, val)?,
            "boost_bonus" => self.boost_bonus = parse_finite_f64(raw_key, val)?,
            "boost_common_occ" => self.boost_common_occ = parse_i64(raw_key, val)?,
            "english_fallback" => self.english_fallback = parse_bool(raw_key, val)?,
            "mixed_code_switching" => self.mixed_code_switching = parse_bool(raw_key, val)?,
            "english_max_len" => self.english_max_len = parse_usize(raw_key, val)?,
            "english_min_count" => self.english_min_count = parse_usize(raw_key, val)?,
            "seen_limit" => self.seen_limit = parse_usize(raw_key, val)?,
            "english_limit" => self.english_limit = parse_usize(raw_key, val)?,
            "occurrence_prefix" => self.occurrence_prefix = parse_usize(raw_key, val)?,

            // User choices & context
            "mixture_weights" | "weights" => self.mixture_weights = parse_weights(raw_key, val)?,
            "recent_words" => self.recent_words = parse_usize(raw_key, val)?,
            "recent_weight" => self.recent_weight = parse_finite_f64(raw_key, val)?,
            "screen_chars" => self.screen_chars = parse_usize(raw_key, val)?,
            "screen_weight" => self.screen_weight = parse_finite_f64(raw_key, val)?,
            "screen_min_words" => self.screen_min_words = parse_usize(raw_key, val)?,
            "screen_ttl" => self.screen_ttl = parse_finite_f64(raw_key, val)?,
            "pick_bonus" => self.pick_bonus = parse_finite_f64(raw_key, val)?,
            "pick_min_symbols" => self.pick_min_symbols = parse_usize(raw_key, val)?,
            "correction_max_words" => self.correction_max_words = parse_usize(raw_key, val)?,
            "correction_seconds" => self.correction_seconds = parse_finite_f64(raw_key, val)?,
            "max_context_chars" => self.max_context_chars = parse_usize(raw_key, val)?,
            "client_context_chars" => self.client_context_chars = parse_usize(raw_key, val)?,
            "context_overlap_min" => self.context_overlap_min = parse_usize(raw_key, val)?,
            "typed_memory" => self.typed_memory = parse_usize(raw_key, val)?,

            // N-gram fusion
            "ngram_weight" => self.ngram_weight = parse_finite_f64(raw_key, val)?,
            "ngram_weight_no_ctx" => self.ngram_weight_no_ctx = parse_finite_f64(raw_key, val)?,
            "ngram_nbest" => self.ngram_nbest = parse_usize(raw_key, val)?,
            "ngram_beam" => self.ngram_beam = parse_usize(raw_key, val)?,
            "ngram_per_syllable" => self.ngram_per_syllable = parse_usize(raw_key, val)?,
            "but_last_nbest" => self.but_last_nbest = parse_usize(raw_key, val)?,
            "but_last_min_chars" => self.but_last_min_chars = parse_usize(raw_key, val)?,
            "but_last_per_first" => self.but_last_per_first = parse_usize(raw_key, val)?,
            "prefix_lattice" => self.prefix_lattice = parse_bool(raw_key, val)?,
            "prefix_nbest" => self.prefix_nbest = parse_usize(raw_key, val)?,
            "prefix_nbest_spelled" => self.prefix_nbest_spelled = parse_usize(raw_key, val)?,
            "prefix_beam" => self.prefix_beam = parse_usize(raw_key, val)?,
            "prefix_per_whole" => self.prefix_per_whole = parse_usize(raw_key, val)?,
            "prefix_per_first" => self.prefix_per_first = parse_usize(raw_key, val)?,
            "lattice_standalone_readings" => {
                self.lattice_standalone_readings = parse_bool(raw_key, val)?;
            }

            // Typing model
            "typed_in_full" => self.typed_in_full = parse_finite_f64(raw_key, val)?,
            "typed_but_last" => self.typed_but_last = parse_finite_f64(raw_key, val)?,
            "typed_mostly_full" => self.typed_mostly_full = parse_finite_f64(raw_key, val)?,
            "mostly_full_whole" => self.mostly_full_whole = parse_finite_f64(raw_key, val)?,
            "mostly_full_first" => self.mostly_full_first = parse_finite_f64(raw_key, val)?,
            "mostly_full_part" => self.mostly_full_part = parse_finite_f64(raw_key, val)?,
            "char_whole" => self.char_whole = parse_finite_f64(raw_key, val)?,
            "char_part" => self.char_part = parse_finite_f64(raw_key, val)?,
            "reading_prior_weight" => self.reading_prior_weight = parse_finite_f64(raw_key, val)?,
            "reading_prior_floor" => self.reading_prior_floor = parse_finite_f64(raw_key, val)?,
            "reading_prior_smoothing" => {
                self.reading_prior_smoothing = parse_finite_f64(raw_key, val)?;
            }
            "alignment_prior_weight" => {
                self.alignment_prior_weight = parse_finite_f64(raw_key, val)?;
            }
            "alignment_memo_limit" => self.alignment_memo_limit = parse_usize(raw_key, val)?,
            "standalone_other_share" => {
                self.standalone_other_share = parse_finite_f64(raw_key, val)?;
            }

            // Variant spellings
            "variant_ngram_weight" => self.variant_ngram_weight = parse_finite_f64(raw_key, val)?,

            // Right context
            "right_context_chars" => self.right_context_chars = parse_usize(raw_key, val)?,
            "right_ngram_weight" => self.right_ngram_weight = parse_finite_f64(raw_key, val)?,
            "right_ngram_chars" => self.right_ngram_chars = parse_usize(raw_key, val)?,
            "right_lm_top" => self.right_lm_top = parse_usize(raw_key, val)?,
            "right_lm_weight" => self.right_lm_weight = parse_finite_f64(raw_key, val)?,
            "right_lm_chars" => self.right_lm_chars = parse_usize(raw_key, val)?,

            // v0.3 ranker & polish
            "v03_ranking" => self.v03_ranking = parse_bool(raw_key, val)?,
            "v03_rerank_top" => self.v03_rerank_top = parse_usize(raw_key, val)?,
            "v03_lgbm_weight" => self.v03_lgbm_weight = parse_finite_f64(raw_key, val)?,
            "v03_uni_cold_bonus" => self.v03_uni_cold_bonus = parse_finite_f64(raw_key, val)?,
            "pronoun_prefer_default" => self.pronoun_prefer_default = parse_bool(raw_key, val)?,
            "pronoun_default_nats" => self.pronoun_default_nats = parse_finite_f64(raw_key, val)?,
            "single_char_polish" => self.single_char_polish = parse_bool(raw_key, val)?,
            "single_char_lm_weight" => {
                self.single_char_lm_weight = parse_finite_f64(raw_key, val)?;
            }
            "single_char_occ_weight" => {
                self.single_char_occ_weight = parse_finite_f64(raw_key, val)?;
            }
            "single_char_keys_weight" => {
                self.single_char_keys_weight = parse_finite_f64(raw_key, val)?;
            }
            "homophone_polish" => self.homophone_polish = parse_bool(raw_key, val)?,
            "homophone_polish_min_chars" => {
                self.homophone_polish_min_chars = parse_usize(raw_key, val)?;
            }
            "homophone_polish_pos" => self.homophone_polish_pos = parse_usize(raw_key, val)?,
            "homophone_polish_per_pos" => {
                self.homophone_polish_per_pos = parse_usize(raw_key, val)?;
            }
            "homophone_polish_margin" => {
                self.homophone_polish_margin = parse_finite_f64(raw_key, val)?;
            }

            // v0.7.0 upgrades
            "bpe_token_healing" => self.bpe_token_healing = parse_bool(raw_key, val)?,
            "context_english_boost" => self.context_english_boost = parse_bool(raw_key, val)?,
            "surprise_typo_rescue" => self.surprise_typo_rescue = parse_bool(raw_key, val)?,
            "surprise_fuzzy_threshold" => {
                self.surprise_fuzzy_threshold = parse_finite_f64(raw_key, val)?;
            }
            "fuzzy_surprise_penalty" => {
                self.fuzzy_surprise_penalty = parse_finite_f64(raw_key, val)?;
            }
            "exact_syllable_prior" => self.exact_syllable_prior = parse_bool(raw_key, val)?,
            "mixed_tone_part_penalty" => {
                self.mixed_tone_part_penalty = parse_finite_f64(raw_key, val)?;
            }
            "mixed_tone_first_penalty" => {
                self.mixed_tone_first_penalty = parse_finite_f64(raw_key, val)?;
            }

            "screen_lm_chars" => self.screen_lm_chars = parse_usize(raw_key, val)?,
            "screen_lm_min_cjk" => self.screen_lm_min_cjk = parse_usize(raw_key, val)?,
            "screen_lm_min_cjk_ratio" => {
                self.screen_lm_min_cjk_ratio = parse_finite_f64(raw_key, val)?;
            }

            _ => return Err(format!("unknown tuning override key: `{raw_key}`")),
        }
        Ok(())
    }

    fn apply_engine_entry(&mut self, raw_key: &str, val: &Value) -> Result<(), String> {
        let key = raw_key.to_ascii_lowercase();
        match key.as_str() {
            "weights" | "mixture_weights" => self.mixture_weights = parse_weights(raw_key, val)?,
            "exact_top" => self.exact_top = parse_opt_usize(raw_key, val)?,
            "prefix_budget" => self.prefix_budget = parse_opt_usize(raw_key, val)?,
            "quantize_bits" => self.quantize_bits = parse_opt_usize(raw_key, val)?,
            "mlx_cache_mb" => self.mlx_cache_mb = parse_usize(raw_key, val)?,
            // Non-Tuning Engine kwargs passed via `evals/typing_eval.py --override`:
            // accepted here (validated for type) so callers can pass the full override JSON.
            "top_k" => {
                let _ = parse_usize(raw_key, val)?;
            }
            "swaps" | "fuzzy" | "ngram_fusion" | "use_lm" => {
                let _ = parse_bool(raw_key, val)?;
            }
            "packs" => {
                parse_strings(raw_key, val)?;
            }
            _ => return self.apply_const_entry(raw_key, val),
        }
        Ok(())
    }

    /// Apply JSON overrides matching `evals/typing_eval.py --override` and
    /// `evals/rust_engine.py` (`{"const": {...}, "engine": {...}}`), as well as
    /// flat `UPPER_SNAKE_CASE` / `lower_snake_case` keys.
    ///
    /// Atomic: on any parse or validation error, `self` is left unchanged.
    pub fn apply_overrides_json(&mut self, json: &str) -> Result<(), String> {
        let parsed: Value =
            serde_json::from_str(json).map_err(|e| format!("invalid overrides JSON: {e}"))?;
        let obj = parsed
            .as_object()
            .ok_or_else(|| "overrides JSON must be a JSON object".to_string())?;

        let mut next = self.clone();
        for (key, val) in obj {
            match key.as_str() {
                "const" => {
                    let const_obj = val
                        .as_object()
                        .ok_or_else(|| "`const` override section must be a JSON object".to_string())?;
                    for (k, v) in const_obj {
                        next.apply_const_entry(k, v)?;
                    }
                }
                "engine" => {
                    let engine_obj = val
                        .as_object()
                        .ok_or_else(|| "`engine` override section must be a JSON object".to_string())?;
                    for (k, v) in engine_obj {
                        next.apply_engine_entry(k, v)?;
                    }
                }
                _ => next.apply_const_entry(key, val)?,
            }
        }
        *self = next;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_apply_overrides_json_nested_and_flat() {
        let mut t = Tuning::default();
        t.apply_overrides_json(
            r#"{
                "const": {
                    "NGRAM_NBEST": 20,
                    "PREFIX_LATTICE": false,
                    "LM_BEAM_ABBREVIATED": 16,
                    "exact_top": null,
                    "v03_lgbm_weight": 0.12
                },
                "engine": {
                    "weights": [0.5, 0.2, 0.3],
                    "top_k": 80,
                    "swaps": true
                }
            }"#,
        )
        .unwrap();
        assert_eq!(t.ngram_nbest, 20);
        assert!(!t.prefix_lattice);
        assert_eq!(t.lm_beam_abbreviated, Some(16));
        assert_eq!(t.exact_top, None);
        assert!((t.v03_lgbm_weight - 0.12).abs() < 1e-12);
        assert_eq!(t.mixture_weights, (0.5, 0.2, 0.3));

        // Flat UPPER_SNAKE_CASE and lower_snake_case keys
        t.apply_overrides_json(r#"{"RIGHT_LM_TOP": 4, "homophone_polish_margin": 1.25}"#)
            .unwrap();
        assert_eq!(t.right_lm_top, 4);
        assert!((t.homophone_polish_margin - 1.25).abs() < 1e-12);
    }

    #[test]
    fn test_apply_overrides_json_rejects_bad_keys_and_is_atomic() {
        let mut t = Tuning::default();
        let orig_nbest = t.ngram_nbest;
        let err = t
            .apply_overrides_json(r#"{"const": {"NGRAM_NBEST": 99, "NO_SUCH_KEY": 1}}"#)
            .unwrap_err();
        assert!(err.contains("NO_SUCH_KEY"));
        // Atomic rollback: NGRAM_NBEST must not have been mutated.
        assert_eq!(t.ngram_nbest, orig_nbest);

        assert!(t.apply_overrides_json(r#"{"engine": {"weights": [0.5, 0.5]}}"#).is_err());
        assert!(t.apply_overrides_json("[]").is_err());
        assert!(t.apply_overrides_json("{bad json").is_err());
    }

    #[test]
    fn test_env_f64_rejects_non_finite() {
        // Test parsing helper logic directly via env var unique to this test.
        let key = "ZHIYIN_TEST_ENV_F64_NON_FINITE";
        std::env::set_var(key, "NaN");
        assert_eq!(env_f64(key, 1.5), 1.5);
        std::env::set_var(key, "inf");
        assert_eq!(env_f64(key, 1.5), 1.5);
        std::env::set_var(key, "-infinity");
        assert_eq!(env_f64(key, 1.5), 1.5);
        std::env::set_var(key, "2.25");
        assert_eq!(env_f64(key, 1.5), 2.25);
        std::env::remove_var(key);
    }
}

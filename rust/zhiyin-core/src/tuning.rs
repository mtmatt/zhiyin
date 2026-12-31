//! All ranking and engine tuning constants, matching `zhiyin/engine/tuning.py` 1-for-1.

use std::collections::HashMap;
use std::env;

fn env_f64(name: &str, default: f64) -> f64 {
    env::var(name)
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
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
    pub lm_splits: usize,
    pub lm_min_groups: usize,
    pub lm_max_abbreviated_groups: usize,
    pub lm_char_share: f64,
    pub lm_reading_share: f64,
    pub dag_whole_syllable: bool,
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
            lm_splits: 2,
            lm_min_groups: 3,
            lm_max_abbreviated_groups: 6,
            lm_char_share: 0.0005,
            lm_reading_share: 0.005,
            dag_whole_syllable: true,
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
        }
    }
}

//! Dachen Zhuyin keyboard layout, syllable normalization, and segmentation
//! matching `zhiyin/engine/zhuyin.py` and `zhiyin/collision_stats.py` 1-for-1.

use std::collections::HashSet;

pub const TONE1: char = 'ˉ';
pub const TONE_MARKS: [char; 4] = ['ˊ', 'ˇ', 'ˋ', '˙'];
pub const TONE_SYMBOLS: [char; 5] = ['ˊ', 'ˇ', 'ˋ', '˙', 'ˉ'];

/// Standard Dachen (大千) layout: (key, zhuyin_symbol). Space is TONE1 (`ˉ`).
pub const DACHEN: &[(char, char)] = &[
    ('1', 'ㄅ'), ('q', 'ㄆ'), ('a', 'ㄇ'), ('z', 'ㄈ'),
    ('2', 'ㄉ'), ('w', 'ㄊ'), ('s', 'ㄋ'), ('x', 'ㄌ'),
    ('3', 'ˇ'), ('e', 'ㄍ'), ('d', 'ㄎ'), ('c', 'ㄏ'),
    ('4', 'ˋ'), ('r', 'ㄐ'), ('f', 'ㄑ'), ('v', 'ㄒ'),
    ('5', 'ㄓ'), ('t', 'ㄔ'), ('g', 'ㄕ'), ('b', 'ㄖ'),
    ('6', 'ˊ'), ('y', 'ㄗ'), ('h', 'ㄘ'), ('n', 'ㄙ'),
    ('7', '˙'), ('u', 'ㄧ'), ('j', 'ㄨ'), ('m', 'ㄩ'),
    ('8', 'ㄚ'), ('i', 'ㄛ'), ('k', 'ㄜ'), (',', 'ㄝ'),
    ('9', 'ㄞ'), ('o', 'ㄟ'), ('l', 'ㄠ'), ('.', 'ㄡ'),
    ('0', 'ㄢ'), ('p', 'ㄣ'), (';', 'ㄤ'), ('/', 'ㄥ'),
    ('-', 'ㄦ'), (' ', TONE1),
];

#[inline]
pub fn dachen_symbol(key: char) -> Option<char> {
    for &(k, sym) in DACHEN {
        if k == key {
            return Some(sym);
        }
    }
    None
}

#[inline]
pub fn key_of(sym: char) -> Option<char> {
    for &(k, s) in DACHEN {
        if s == sym {
            return Some(k);
        }
    }
    None
}

#[inline]
pub fn is_tone(ch: char) -> bool {
    matches!(ch, 'ˊ' | 'ˇ' | 'ˋ' | '˙' | 'ˉ')
}

#[inline]
pub fn is_zhuyin_letter(ch: char) -> bool {
    let cp = ch as u32;
    (0x3105..=0x3129).contains(&cp)
}

#[inline]
pub fn is_cjk(ch: char) -> bool {
    let cp = ch as u32;
    (0x3400..=0x9FFF).contains(&cp)
        || (0xF900..=0xFAFF).contains(&cp)
        || (0x20000..=0x3FFFF).contains(&cp)
}

// The values of `category`.
pub const INITIAL: u8 = 0;
pub const MEDIAL: u8 = 1;
pub const FINAL: u8 = 2;
pub const TONE: u8 = 3;

/// Position class inside a syllable: initial (0) < medial (1) < final (2) < tone (3).
/// Matches `zhuyin.category(sym)` exactly.
#[inline]
pub fn category(sym: char) -> u8 {
    match sym {
        'ㄅ' | 'ㄆ' | 'ㄇ' | 'ㄈ' | 'ㄉ' | 'ㄊ' | 'ㄋ' | 'ㄌ' | 'ㄍ' | 'ㄎ' | 'ㄏ'
        | 'ㄐ' | 'ㄑ' | 'ㄒ' | 'ㄓ' | 'ㄔ' | 'ㄕ' | 'ㄖ' | 'ㄗ' | 'ㄘ' | 'ㄙ' => INITIAL,
        'ㄧ' | 'ㄨ' | 'ㄩ' => MEDIAL,
        'ˊ' | 'ˇ' | 'ˋ' | '˙' | 'ˉ' => TONE,
        _ => FINAL,
    }
}

#[inline]
pub fn has_tone(symbols: &[char]) -> bool {
    symbols.iter().any(|&c| is_tone(c))
}

#[inline]
pub fn strip_tone(syllable: &str) -> &str {
    syllable.trim_end_matches(|c| is_tone(c))
}

/// Matches `collision_stats.normalize_syllable(token)`.
pub fn normalize_syllable(token: &str) -> Option<String> {
    let owned;
    let tok = if let Some(rest) = token.strip_prefix('˙') {
        owned = format!("{rest}˙");
        owned.as_str()
    } else {
        token
    };
    let body = tok.trim_end_matches(|c| is_tone(c));
    let tone = &tok[body.len()..];
    if body.is_empty() || tone.chars().count() > 1 || body.chars().any(|c| !is_zhuyin_letter(c)) {
        return None;
    }
    let mut out = String::with_capacity(body.len() + 3);
    out.push_str(body);
    if tone.is_empty() {
        out.push(TONE1);
    } else {
        out.push_str(tone);
    }
    Some(out)
}

/// Matches `collision_stats.is_subsequence(typed, syllable)`.
#[inline]
pub fn is_subsequence(typed: &str, syllable: &str) -> bool {
    let mut t_iter = typed.chars();
    let mut s_iter = syllable.chars();
    let Some(t0) = t_iter.next() else {
        return false;
    };
    let Some(s0) = s_iter.next() else {
        return false;
    };
    if t0 != s0 {
        return false;
    }
    for tc in t_iter {
        if !s_iter.any(|sc| sc == tc) {
            return false;
        }
    }
    true
}

/// Exact port of `zhuyin.segmentations(symbols, limit=256, valid_groups=None)`.
///
/// Returns `Vec<(Vec<String>, i32)>` sorted stably by `(cost, groups.len())`,
/// matching Python's `sorted(out, key=lambda x: (x[1], len(x[0])))`.
pub fn segmentations(
    symbols: &[char],
    limit: usize,
    valid_groups: Option<&HashSet<String>>,
) -> Vec<(Vec<String>, i32)> {
    let mut out: Vec<(Vec<String>, i32)> = Vec::new();
    if limit == 0 {
        return out;
    }
    if !symbols.is_empty() {
        if category(symbols[0]) == 3 {
            return out;
        }
        for w in symbols.windows(2) {
            if category(w[0]) == 3 && category(w[1]) == 3 {
                return out;
            }
        }
    }
    let spelled_out = has_tone(symbols);
    let mut cur: Vec<String> = Vec::with_capacity(symbols.len());

    fn walk(
        i: usize,
        symbols: &[char],
        limit: usize,
        spelled_out: bool,
        valid_groups: Option<&HashSet<String>>,
        cur: &mut Vec<String>,
        out: &mut Vec<(Vec<String>, i32)>,
        cost: i32,
    ) {
        if out.len() >= limit {
            return;
        }
        if i == symbols.len() {
            out.push((cur.clone(), cost));
            return;
        }
        let sym = symbols[i];
        let sym_cat = category(sym);
        let mut can_join = false;
        if let Some(last) = cur.last() {
            if let Some(last_ch) = last.chars().last() {
                if sym_cat > category(last_ch) {
                    can_join = true;
                }
            }
        }
        if can_join && sym_cat != 3 {
            if let Some(vg) = valid_groups {
                let last = cur.last().unwrap();
                let mut joined = String::with_capacity(last.len() + sym.len_utf8());
                joined.push_str(last);
                joined.push(sym);
                if !vg.contains(&joined) {
                    can_join = false;
                }
            }
        }
        if can_join {
            let last = cur.last_mut().unwrap();
            let prev_len = last.len();
            last.push(sym);
            walk(i + 1, symbols, limit, spelled_out, valid_groups, cur, out, cost);
            cur.last_mut().unwrap().truncate(prev_len);
        }
        if sym_cat != 3 {
            let mut s = String::with_capacity(sym.len_utf8());
            s.push(sym);
            cur.push(s);
            let add = if can_join && spelled_out { 1 } else { 0 };
            walk(
                i + 1,
                symbols,
                limit,
                spelled_out,
                valid_groups,
                cur,
                out,
                cost + add,
            );
            cur.pop();
        }
    }

    walk(0, symbols, limit, spelled_out, valid_groups, &mut cur, &mut out, 0);
    // Rust's `sort_by_key` is a stable sort (Timsort/drift sort), matching Python's Timsort.
    out.sort_by_key(|(groups, cost)| (*cost, groups.len()));
    out
}

/// Strip trailing Space (`ˉ`) immediately after a tone mark.
/// Matches `core._strip_trailing_space_delimiter`.
pub fn strip_trailing_space_delimiter(
    symbols: &[char],
    raw_keys: Option<&str>,
) -> (Vec<char>, Option<String>) {
    let mut n = symbols.len();
    if n >= 2 && symbols[n - 1] == TONE1 && category(symbols[n - 2]) == 3 {
        while n >= 2 && symbols[n - 1] == TONE1 && category(symbols[n - 2]) == 3 {
            n -= 1;
        }
        let out_syms = symbols[..n].to_vec();
        let out_raw = raw_keys.map(|rk| {
            let chars: Vec<char> = rk.chars().collect();
            if chars.len() >= n {
                chars[..n].iter().collect()
            } else {
                rk.to_string()
            }
        });
        return (out_syms, out_raw);
    }
    (symbols.to_vec(), raw_keys.map(|rk| rk.to_string()))
}

/// Build the set of legal toneless syllable subsequences from a collection of normalized syllables.
/// Matches `Lexicon._valid_groups`.
pub fn build_valid_groups<'a>(syllables: impl IntoIterator<Item = &'a str>) -> HashSet<String> {
    let mut out = HashSet::new();
    for syl in syllables {
        let body: Vec<char> = strip_tone(syl).chars().collect();
        let n = body.len();
        if n == 0 || n > 4 {
            continue;
        }
        for mask in 1usize..(1usize << n) {
            let mut s = String::new();
            for (i, &c) in body.iter().enumerate() {
                if (mask & (1 << i)) != 0 {
                    s.push(c);
                }
            }
            out.insert(s);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_segmentations_basic() {
        let syms: Vec<char> = "ㄨㄛˇㄇ".chars().collect();
        let res = segmentations(&syms, 256, None);
        assert_eq!(res.len(), 2);
        assert_eq!(res[0], (vec!["ㄨㄛˇ".to_string(), "ㄇ".to_string()], 0));
        assert_eq!(
            res[1],
            (vec!["ㄨ".to_string(), "ㄛˇ".to_string(), "ㄇ".to_string()], 1)
        );
    }

    #[test]
    fn test_segmentations_rejects_leading_and_double_tone() {
        let leading: Vec<char> = "ˇㄨ".chars().collect();
        assert!(segmentations(&leading, 256, None).is_empty());
        let double: Vec<char> = "ㄨˇˋ".chars().collect();
        assert!(segmentations(&double, 256, None).is_empty());
    }

    #[test]
    fn test_segmentations_with_valid_groups() {
        let vg = build_valid_groups(["ㄗˉ", "ㄧˉ", "ㄐㄧˉ", "ㄨˉ"]);
        // ㄗㄧ is NOT a legal Mandarin syllable -> must split as [ㄗ, ㄧ]
        let syms: Vec<char> = "ㄗㄧ".chars().collect();
        let res = segmentations(&syms, 256, Some(&vg));
        assert_eq!(res, vec![(vec!["ㄗ".to_string(), "ㄧ".to_string()], 0)]);

        // ㄐㄧ IS a legal Mandarin syllable -> can join OR split
        let syms2: Vec<char> = "ㄐㄧ".chars().collect();
        let res2 = segmentations(&syms2, 256, Some(&vg));
        assert_eq!(
            res2,
            vec![
                (vec!["ㄐㄧ".to_string()], 0),
                (vec!["ㄐ".to_string(), "ㄧ".to_string()], 0),
            ]
        );
    }

    #[test]
    fn test_normalize_syllable() {
        assert_eq!(normalize_syllable("˙ㄉㄜ"), Some("ㄉㄜ˙".to_string()));
        assert_eq!(normalize_syllable("ㄇㄚ"), Some("ㄇㄚˉ".to_string()));
        assert_eq!(normalize_syllable("ㄇㄚˉ"), Some("ㄇㄚˉ".to_string()));
        assert_eq!(normalize_syllable("abc"), None);
    }

    #[test]
    fn test_strip_trailing_space_delimiter() {
        let syms: Vec<char> = "ㄐㄧㄣˉㄊㄧㄢˉˉ".chars().collect();
        let (s, r) = strip_trailing_space_delimiter(&syms, Some("rup wu0  "));
        assert_eq!(s.iter().collect::<String>(), "ㄐㄧㄣˉㄊㄧㄢˉ");
        assert_eq!(r.as_deref(), Some("rup wu0 "));
    }
}

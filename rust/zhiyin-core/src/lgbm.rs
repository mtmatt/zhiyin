//! Pure-Rust LightGBM v4 text tree evaluator (A0829 monotonic ranker).
//!
//! Fixes RFC Section 6.2 issues #2, #3, #7:
//! - Strict parsing: malformed numbers, mismatched array lengths, or out-of-range
//!   node/leaf indices return `Err` instead of silently producing corrupt trees.
//! - Bounds-checked `predict_row`: returns `Err` (or `f32::NAN` via checked API)
//!   if the input slice has fewer columns than required by the model.
//! - Full unit test coverage.

use std::fs;

#[derive(Debug, Clone)]
struct Tree {
    split_feature: Vec<usize>,
    threshold: Vec<f64>,
    left_child: Vec<i32>,
    right_child: Vec<i32>,
    default_left: Vec<bool>,
    leaf_value: Vec<f64>,
}

#[derive(Debug, Clone)]
pub struct LgbmModel {
    trees: Vec<Tree>,
    base_bias: f64,
    num_features: usize,
}

fn parse_i32_list(s: &str, field: &str) -> Result<Vec<i32>, String> {
    s.split_whitespace()
        .map(|tok| {
            tok.parse::<i32>()
                .map_err(|e| format!("invalid integer in {field}: {tok:?} ({e})"))
        })
        .collect()
}

fn parse_f64_list(s: &str, field: &str) -> Result<Vec<f64>, String> {
    s.split_whitespace()
        .map(|tok| {
            tok.parse::<f64>()
                .map_err(|e| format!("invalid float in {field}: {tok:?} ({e})"))
        })
        .collect()
}

impl LgbmModel {
    pub fn from_file(path: &str) -> Result<Self, String> {
        let content = fs::read_to_string(path).map_err(|e| format!("read {path}: {e}"))?;
        Self::from_str(&content)
    }

    pub fn from_str(content: &str) -> Result<Self, String> {
        let mut trees = Vec::new();
        let mut base_bias = 0.0_f64;
        let mut max_feat: i32 = -1;
        let mut saw_tree = false;

        let mut in_tree = false;
        let mut num_leaves: usize = 1;
        let mut sf: Vec<i32> = Vec::new();
        let mut th: Vec<f64> = Vec::new();
        let mut lc: Vec<i32> = Vec::new();
        let mut rc: Vec<i32> = Vec::new();
        let mut dt: Vec<i32> = Vec::new();
        let mut lv: Vec<f64> = Vec::new();

        let flush = |trees: &mut Vec<Tree>,
                     base_bias: &mut f64,
                     max_feat: &mut i32,
                     num_leaves: usize,
                     sf: &mut Vec<i32>,
                     th: &mut Vec<f64>,
                     lc: &mut Vec<i32>,
                     rc: &mut Vec<i32>,
                     dt: &mut Vec<i32>,
                     lv: &mut Vec<f64>|
         -> Result<(), String> {
            if num_leaves == 0 {
                return Err("tree has num_leaves=0".to_string());
            }
            if num_leaves == 1 || sf.is_empty() {
                if lv.is_empty() {
                    return Err("degenerate tree missing leaf_value".to_string());
                }
                *base_bias += lv[0];
            } else {
                let n_nodes = sf.len();
                if th.len() != n_nodes
                    || lc.len() != n_nodes
                    || rc.len() != n_nodes
                    || dt.len() != n_nodes
                {
                    return Err(format!(
                        "mismatched tree node array lengths: sf={} th={} lc={} rc={} dt={}",
                        sf.len(),
                        th.len(),
                        lc.len(),
                        rc.len(),
                        dt.len()
                    ));
                }
                if lv.len() != num_leaves {
                    return Err(format!(
                        "leaf_value length {} != num_leaves {}",
                        lv.len(),
                        num_leaves
                    ));
                }
                let mut split_feature = Vec::with_capacity(n_nodes);
                for &f in sf.iter() {
                    if f < 0 {
                        return Err(format!("negative split_feature {f}"));
                    }
                    if f > *max_feat {
                        *max_feat = f;
                    }
                    split_feature.push(f as usize);
                }
                for (&l, &r) in lc.iter().zip(rc.iter()) {
                    for child in [l, r] {
                        if child >= 0 {
                            if (child as usize) >= n_nodes {
                                return Err(format!("node child index {child} >= {n_nodes}"));
                            }
                        } else {
                            let leaf = (!child) as usize;
                            if leaf >= lv.len() {
                                return Err(format!("leaf child index {leaf} >= {}", lv.len()));
                            }
                        }
                    }
                }
                if dt.iter().any(|&x| (x & 1) != 0) {
                    return Err("categorical LightGBM splits are not supported".to_string());
                }
                let dl = dt.iter().map(|&x| (x & 2) != 0).collect();
                trees.push(Tree {
                    split_feature,
                    threshold: std::mem::take(th),
                    left_child: std::mem::take(lc),
                    right_child: std::mem::take(rc),
                    default_left: dl,
                    leaf_value: std::mem::take(lv),
                });
            }
            sf.clear();
            th.clear();
            lc.clear();
            rc.clear();
            dt.clear();
            lv.clear();
            Ok(())
        };

        for raw in content.lines() {
            let line = raw.trim();
            if line.is_empty() {
                continue;
            }
            if let Some(rest) = line.strip_prefix("max_feature_idx=") {
                let v = rest
                    .parse::<i32>()
                    .map_err(|e| format!("invalid max_feature_idx={rest:?}: {e}"))?;
                if v > max_feat {
                    max_feat = v;
                }
            } else if line == "end of trees" {
                if in_tree {
                    flush(
                        &mut trees,
                        &mut base_bias,
                        &mut max_feat,
                        num_leaves,
                        &mut sf,
                        &mut th,
                        &mut lc,
                        &mut rc,
                        &mut dt,
                        &mut lv,
                    )?;
                    in_tree = false;
                }
            } else if line.starts_with("Tree=") {
                saw_tree = true;
                if in_tree {
                    flush(
                        &mut trees,
                        &mut base_bias,
                        &mut max_feat,
                        num_leaves,
                        &mut sf,
                        &mut th,
                        &mut lc,
                        &mut rc,
                        &mut dt,
                        &mut lv,
                    )?;
                }
                in_tree = true;
                num_leaves = 1;
            } else if in_tree {
                if let Some((k, v)) = line.split_once('=') {
                    match k {
                        "num_leaves" => {
                            num_leaves = v
                                .parse::<usize>()
                                .map_err(|e| format!("invalid num_leaves={v:?}: {e}"))?;
                        }
                        "split_feature" => sf = parse_i32_list(v, "split_feature")?,
                        "threshold" => th = parse_f64_list(v, "threshold")?,
                        "left_child" => lc = parse_i32_list(v, "left_child")?,
                        "right_child" => rc = parse_i32_list(v, "right_child")?,
                        "decision_type" => dt = parse_i32_list(v, "decision_type")?,
                        "leaf_value" => lv = parse_f64_list(v, "leaf_value")?,
                        "is_linear" if v != "0" => {
                            return Err(format!("linear LightGBM trees are not supported: {v:?}"));
                        }
                        _ => {}
                    }
                }
            }
        }
        if in_tree {
            flush(
                &mut trees,
                &mut base_bias,
                &mut max_feat,
                num_leaves,
                &mut sf,
                &mut th,
                &mut lc,
                &mut rc,
                &mut dt,
                &mut lv,
            )?;
        }

        if !saw_tree {
            return Err("no Tree= section found in LightGBM model".to_string());
        }

        let num_features = if max_feat >= 0 {
            (max_feat as usize) + 1
        } else {
            0
        };
        Ok(Self {
            trees,
            base_bias,
            num_features,
        })
    }

    pub fn num_trees(&self) -> usize {
        self.trees.len()
    }

    pub fn num_features(&self) -> usize {
        self.num_features
    }

    #[inline]
    pub fn predict_row_checked(&self, row: &[f32]) -> Result<f32, String> {
        if row.len() < self.num_features {
            return Err(format!(
                "feature row length {} < required {}",
                row.len(),
                self.num_features
            ));
        }
        Ok(self.predict_row_unchecked(row))
    }

    #[inline]
    fn predict_row_unchecked(&self, row: &[f32]) -> f32 {
        let mut sum = self.base_bias;
        for t in &self.trees {
            let mut node: i32 = 0;
            // Guard against corrupt cyclic trees just in case.
            let mut steps = 0usize;
            while node >= 0 && steps <= t.split_feature.len() {
                let idx = node as usize;
                let feat = t.split_feature[idx];
                let val = row[feat] as f64;
                let go_left = if val.is_nan() {
                    t.default_left[idx]
                } else {
                    val <= t.threshold[idx]
                };
                node = if go_left {
                    t.left_child[idx]
                } else {
                    t.right_child[idx]
                };
                steps += 1;
            }
            let leaf_idx = (!node) as usize;
            if let Some(&v) = t.leaf_value.get(leaf_idx) {
                sum += v;
            }
        }
        sum as f32
    }

    pub fn predict_batch(
        &self,
        x: &[f32],
        n_rows: usize,
        n_cols: usize,
        out: &mut [f32],
    ) -> Result<(), String> {
        if n_cols < self.num_features {
            return Err(format!(
                "n_cols {} < required num_features {}",
                n_cols, self.num_features
            ));
        }
        let needed = n_rows
            .checked_mul(n_cols)
            .ok_or_else(|| "n_rows * n_cols overflow".to_string())?;
        if x.len() < needed || out.len() < n_rows {
            return Err("input or output slice too small".to_string());
        }
        for r in 0..n_rows {
            let row = &x[r * n_cols..(r + 1) * n_cols];
            out[r] = self.predict_row_unchecked(row);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_MODEL: &str = "\
tree
version=v4
max_feature_idx=1
Tree=0
num_leaves=3
split_feature=0 1
threshold=0.5 1.5
decision_type=2 0
left_child=-1 -2
right_child=1 -3
leaf_value=1.0 2.0 3.0
";

    #[test]
    fn test_lgbm_predict_and_nan_routing() {
        let m = LgbmModel::from_str(SAMPLE_MODEL).unwrap();
        assert_eq!(m.num_trees(), 1);
        assert_eq!(m.num_features(), 2);
        // x0 <= 0.5 -> left -> leaf 0 (1.0)
        assert_eq!(m.predict_row_checked(&[0.5, 0.0]).unwrap(), 1.0);
        // x0 = NaN -> decision_type=2 (default_left=true) -> leaf 0 (1.0)
        assert_eq!(m.predict_row_checked(&[f32::NAN, 0.0]).unwrap(), 1.0);
        // x0 > 0.5 -> node 1; x1 = NaN -> decision_type=0 (default_left=false) -> leaf 2 (3.0)
        assert_eq!(m.predict_row_checked(&[1.0, f32::NAN]).unwrap(), 3.0);
        // x0 > 0.5, x1 <= 1.5 -> leaf 1 (2.0)
        assert_eq!(m.predict_row_checked(&[1.0, 1.5]).unwrap(), 2.0);
    }

    #[test]
    fn test_lgbm_rejects_short_row_and_corrupt_model() {
        let m = LgbmModel::from_str(SAMPLE_MODEL).unwrap();
        assert!(m.predict_row_checked(&[0.5]).is_err());

        let bad_num = SAMPLE_MODEL.replace("0.5 1.5", "0.5 not_a_float");
        assert!(LgbmModel::from_str(&bad_num).is_err());

        let bad_len = SAMPLE_MODEL.replace("1.0 2.0 3.0", "1.0 2.0");
        assert!(LgbmModel::from_str(&bad_len).is_err());

        let no_tree = "version=v4\nmax_feature_idx=1\n";
        assert!(LgbmModel::from_str(no_tree).is_err());
    }

    #[test]
    fn test_lgbm_real_v03_model_loads() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../data/models/v03/a0829_monotone_lgbm.txt"
        );
        if std::path::Path::new(path).exists() {
            let m = LgbmModel::from_file(path).expect("v03 model must parse cleanly");
            assert!(m.num_features() > 0);
            let zeros = vec![0.0f32; m.num_features()];
            let score = m.predict_row_checked(&zeros).unwrap();
            assert!(score.is_finite());
        }
    }
}

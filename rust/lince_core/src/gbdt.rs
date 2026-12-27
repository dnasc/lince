//! Pure-Rust evaluator for CatBoost JSON models (oblivious trees, float features, RawFormulaVal).
//!
//! Two evaluators with identical results (same per-row summation order over trees):
//! * `predict_row`: one row at a time (binarise, then bit-ops per tree).
//! * `predict_cols` / `topk_group`: CatBoost-style blocks. Each feature is binarised once per row against its
//!   sorted unique borders (u8 bins, feature-major), then trees are walked tree-major over a block of rows:
//!   the leaf index of every row is built with vectorisable compare/shift/or over contiguous columns.
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use serde_json::Value;

#[cfg_attr(feature = "stubs", pyo3_stub_gen::derive::gen_stub_pyclass)]
#[pyclass]
pub struct Gbdt {
    n_features: usize,
    n_categorical: usize,
    /// per tree: offset into splits (feat, border) and leaves
    depth: Vec<u8>,
    split_off: Vec<usize>,
    leaf_off: Vec<usize>,
    feat: Vec<u32>,
    border: Vec<f32>,
    /// NaN-comparison result per split (true when NaN is treated as Max = "AsTrue")
    nan_gt: Vec<bool>,
    nan_max: Vec<bool>,
    /// per feature: sorted unique borders; `pos[s]` = index of split s's border in it
    fborders: Vec<Vec<f32>>,
    pos: Vec<u16>,
    fp: Vec<(u16, u16)>,
    leaves: Vec<f64>,
    scale: f64,
    bias: f64,
    /// block evaluator applies: all trees have depth <= 8 and every feature has <= 254 borders (u8 bins)
    fast: bool,
    /// features that occur in some split
    used: Vec<u16>,
    /// per tree: max / min leaf value, and suffix sums over trees of (max - min) (len = trees + 1)
    tmax: Vec<f64>,
    tmin: Vec<f64>,
    suffix_range: Vec<f64>,
}

/// Rows per block of the tree-major evaluator.
const BLK: usize = 128;
/// Trees per step of the early-exit evaluator.
const TREE_CHUNK: usize = 64;

fn err(m: impl Into<String>) -> String {
    m.into()
}

impl Gbdt {
    pub fn parse(text: &str) -> Result<Gbdt, String> {
        let v: Value = serde_json::from_str(text).map_err(|e| err(e.to_string()))?;
        let ff = v["features_info"]["float_features"]
            .as_array()
            .ok_or("no float_features")?;
        // float_feature_index -> (flat index, nan treatment)
        let mut map = std::collections::HashMap::new();
        let mut n_features = 0usize;
        for f in ff {
            let fi = f["feature_index"].as_u64().ok_or("feature_index")? as usize;
            let flat = f["flat_feature_index"]
                .as_u64()
                .ok_or("flat_feature_index")? as usize;
            let nt = f["nan_value_treatment"]
                .as_str()
                .unwrap_or("AsIs")
                .to_string();
            n_features = n_features.max(flat + 1);
            map.insert(fi, (flat, nt));
        }
        if v.get("trees").is_some() {
            return Err(err("non-symmetric trees not supported"));
        }
        let trees = v["oblivious_trees"]
            .as_array()
            .ok_or("no oblivious_trees")?;
        let n_categorical = v["features_info"]["categorical_features"]
            .as_array()
            .map_or(0, |a| a.len());
        let mut g = Gbdt {
            n_features,
            n_categorical,
            depth: vec![],
            split_off: vec![0],
            leaf_off: vec![0],
            feat: vec![],
            border: vec![],
            nan_gt: vec![],
            nan_max: vec![],
            fborders: vec![],
            pos: vec![],
            fp: vec![],
            leaves: vec![],
            scale: 1.0,
            bias: 0.0,
            fast: false,
            used: vec![],
            tmax: vec![],
            tmin: vec![],
            suffix_range: vec![],
        };
        for t in trees {
            let sp = t["splits"].as_array().ok_or("splits")?;
            let lv = t["leaf_values"].as_array().ok_or("leaf_values")?;
            if lv.len() != 1usize << sp.len() {
                return Err(err("leaf_values size mismatch (multi-dim?)"));
            }
            for s in sp {
                if s["split_type"].as_str().unwrap_or("FloatFeature") != "FloatFeature" {
                    return Err(err("only FloatFeature splits supported"));
                }
                let fi = s["float_feature_index"]
                    .as_u64()
                    .ok_or("float_feature_index")? as usize;
                let (flat, nt) = map.get(&fi).ok_or("unknown feature")?;
                if nt == "Error" { /* treated like AsIs: NaN is invalid input in CatBoost */ }
                g.feat.push(*flat as u32);
                g.border.push(s["border"].as_f64().ok_or("border")? as f32);
                g.nan_gt.push(nt == "AsTrue");
            }
            for l in lv {
                g.leaves.push(l.as_f64().ok_or("leaf")?);
            }
            g.depth.push(sp.len() as u8);
            g.split_off.push(g.feat.len());
            g.leaf_off.push(g.leaves.len());
        }
        g.nan_max = vec![false; n_features];
        for (s, &f) in g.feat.iter().enumerate() {
            if g.nan_gt[s] {
                g.nan_max[f as usize] = true;
            }
        }
        g.fborders = vec![vec![]; n_features];
        for (s, &f) in g.feat.iter().enumerate() {
            g.fborders[f as usize].push(g.border[s]);
        }
        for b in g.fborders.iter_mut() {
            b.sort_by(|a, c| a.total_cmp(c));
            b.dedup();
            if b.len() > 65000 {
                return Err(err("too many borders"));
            }
        }
        g.pos = g
            .feat
            .iter()
            .zip(&g.border)
            .map(|(&f, b)| g.fborders[f as usize].partition_point(|x| x < b) as u16)
            .collect();
        g.fp = g
            .feat
            .iter()
            .zip(&g.pos)
            .map(|(&f, &p)| (f as u16, p))
            .collect();
        let sb = &v["scale_and_bias"];
        g.scale = sb[0].as_f64().ok_or("scale")?;
        g.bias = match &sb[1] {
            Value::Array(a) if a.len() == 1 => a[0].as_f64().ok_or("bias")?,
            Value::Array(_) => return Err(err("multi-dim bias")),
            o => o.as_f64().ok_or("bias")?,
        };
        g.fast = g.depth.iter().all(|&d| d <= 8) && g.fborders.iter().all(|b| b.len() <= 254);
        let mut used = vec![false; n_features];
        for &f in &g.feat {
            used[f as usize] = true;
        }
        g.used = (0..n_features)
            .filter(|&f| used[f])
            .map(|f| f as u16)
            .collect();
        for t in 0..g.depth.len() {
            let lv = &g.leaves[g.leaf_off[t]..g.leaf_off[t + 1]];
            g.tmax
                .push(lv.iter().cloned().fold(f64::NEG_INFINITY, f64::max));
            g.tmin
                .push(lv.iter().cloned().fold(f64::INFINITY, f64::min));
        }
        g.suffix_range = vec![0.0; g.depth.len() + 1];
        for t in (0..g.depth.len()).rev() {
            g.suffix_range[t] = g.suffix_range[t + 1] + (g.tmax[t] - g.tmin[t]);
        }
        Ok(g)
    }

    pub fn n_features(&self) -> usize {
        self.n_features
    }

    pub fn n_categorical(&self) -> usize {
        self.n_categorical
    }

    /// Number of borders strictly below x (NaN: 0 for Min/AsIs, u16::MAX when the feature's splits use Max).
    #[inline]
    fn bin(&self, f: usize, x: f64, nan_max: bool) -> u16 {
        let x = x as f32;
        if x.is_nan() {
            return if nan_max { u16::MAX } else { 0 };
        }
        self.fborders[f].partition_point(|b| *b < x) as u16
    }

    /// Raw formula value: scale * sum(leaf) + bias.
    pub fn predict_row(&self, row: &[f64]) -> f64 {
        let mut bins = [0u16; 512];
        let mut heap;
        let bins: &mut [u16] = if self.n_features <= 512 {
            &mut bins[..self.n_features]
        } else {
            heap = vec![0u16; self.n_features];
            &mut heap
        };
        for f in 0..self.n_features {
            bins[f] = self.bin(f, row[f], self.nan_max[f]);
        }
        let mut sum = 0.0f64;
        for t in 0..self.depth.len() {
            let sp = &self.fp[self.split_off[t]..self.split_off[t + 1]];
            let mut idx = 0usize;
            for (bit, &(f, p)) in sp.iter().enumerate() {
                // bins.len() == n_features > f by construction
                idx |= ((unsafe { *bins.get_unchecked(f as usize) } > p) as usize) << bit;
            }
            sum += unsafe { *self.leaves.get_unchecked(self.leaf_off[t] + idx) };
        }
        self.scale * sum + self.bias
    }

    /// True when the block evaluator applies to this model.
    pub fn block_ok(&self) -> bool {
        self.fast
    }

    /// Binarise `r` rows (`idx(i)` = row of the columns) into `bins[f * stride + i]` (u8: number of borders
    /// below x; 255 for NaN when the feature's NaN means Max).
    #[inline]
    fn binarize(
        &self,
        cols: &[&[f64]],
        idx: impl Fn(usize) -> usize,
        r: usize,
        stride: usize,
        bins: &mut [u8],
    ) {
        for &f in &self.used {
            let f = f as usize;
            let (col, b, nm) = (cols[f], &self.fborders[f], self.nan_max[f]);
            let dst = &mut bins[f * stride..f * stride + r];
            for (i, d) in dst.iter_mut().enumerate() {
                let x = col[idx(i)] as f32;
                *d = if x.is_nan() {
                    if nm {
                        255
                    } else {
                        0
                    }
                } else {
                    b.partition_point(|v| *v < x) as u8
                };
            }
        }
    }

    /// Adds the leaf values of trees `t0..t1` to `sums[..r]`; per row the trees are added in order, so the
    /// sums equal those of `predict_row`.
    #[inline]
    fn eval_trees(
        &self,
        bins: &[u8],
        r: usize,
        stride: usize,
        t0: usize,
        t1: usize,
        sums: &mut [f64],
        idx: &mut [u8],
    ) {
        let idx = &mut idx[..r];
        for t in t0..t1 {
            let d = self.depth[t] as usize;
            let sp = &self.fp[self.split_off[t]..self.split_off[t + 1]];
            idx.fill(0);
            for (bit, &(f, p)) in sp.iter().enumerate() {
                let col = &bins[f as usize * stride..f as usize * stride + r];
                let p = p as u8;
                for (x, &b) in idx.iter_mut().zip(col) {
                    *x |= ((b > p) as u8) << bit;
                }
            }
            let lv = &self.leaves[self.leaf_off[t]..self.leaf_off[t] + (1usize << d)];
            for (s, &i) in sums[..r].iter_mut().zip(idx.iter()) {
                *s += lv[i as usize];
            }
        }
    }

    /// Scores of rows `sel` (or all `m` rows) from per-feature columns; identical to `predict_row` per row.
    pub fn predict_cols(&self, cols: &[&[f64]], sel: Option<&[usize]>, m: usize) -> Vec<f64> {
        let n = sel.map_or(m, |s| s.len());
        let mut out = vec![0.0f64; n];
        if !self.fast {
            let mut row = vec![0.0f64; self.n_features];
            for i in 0..n {
                let g = sel.map_or(i, |s| s[i]);
                for f in 0..self.n_features {
                    row[f] = cols[f][g];
                }
                out[i] = self.predict_row(&row);
            }
            return out;
        }
        let mut bins = vec![0u8; self.n_features * BLK];
        let mut idx = [0u8; BLK];
        let mut sums = [0.0f64; BLK];
        for start in (0..n).step_by(BLK) {
            let r = BLK.min(n - start);
            self.binarize(
                cols,
                |i| sel.map_or(start + i, |s| s[start + i]),
                r,
                BLK,
                &mut bins,
            );
            sums[..r].fill(0.0);
            self.eval_trees(&bins, r, BLK, 0, self.depth.len(), &mut sums, &mut idx);
            for i in 0..r {
                out[start + i] = self.scale * sums[i] + self.bias;
            }
        }
        out
    }

    /// Rows `lo..hi` (one group) -> the `k` best by (score desc, row asc) as row ids (all rows when the group
    /// has at most k). With `early_exit` the trees are evaluated in chunks and evaluation stops as soon as the
    /// top-k set is decided for sure: the remaining trees can move two rows apart by at most `suffix_range`, so
    /// when the k-th partial sum exceeds the (k+1)-th by more than that (plus a rounding margin) no later tree
    /// can change the set. Returns (kept rows, trees evaluated).
    pub fn topk_group(
        &self,
        cols: &[&[f64]],
        lo: usize,
        hi: usize,
        k: usize,
        early_exit: bool,
    ) -> (Vec<usize>, usize) {
        let r = hi - lo;
        let nt = self.depth.len();
        let order = |sc: &[f64]| -> Vec<usize> {
            let mut o: Vec<usize> = (0..r).collect();
            o.sort_by(|&a, &b| sc[b].total_cmp(&sc[a]).then(a.cmp(&b)));
            o.truncate(k);
            o
        };
        if r <= k {
            return ((lo..hi).collect(), 0);
        }
        if !self.fast || k == 0 {
            let sc: Vec<f64> = (lo..hi)
                .map(|g| {
                    let row: Vec<f64> = (0..self.n_features).map(|f| cols[f][g]).collect();
                    self.predict_row(&row)
                })
                .collect();
            return (order(&sc).into_iter().map(|i| lo + i).collect(), nt);
        }
        let mut sums = vec![0.0f64; r];
        let mut bins = vec![0u8; self.n_features * r];
        let mut idx = vec![0u8; r];
        self.binarize(cols, |i| lo + i, r, r, &mut bins);
        let margin = 1e-9 * (1.0 + 1.0 / self.scale.abs().max(1e-12));
        let mut t = 0;
        while t < nt {
            let t1 = (t + TREE_CHUNK).min(nt);
            self.eval_trees(&bins, r, r, t, t1, &mut sums, &mut idx);
            t = t1;
            if early_exit && self.scale > 0.0 && t < nt {
                let mut tmp = sums.clone();
                tmp.select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a));
                let kth = tmp[k - 1];
                let next = tmp[k..].iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                if kth - next > self.suffix_range[t] + margin {
                    return (order(&sums).into_iter().map(|i| lo + i).collect(), t);
                }
            }
        }
        let sc: Vec<f64> = sums.iter().map(|s| self.scale * s + self.bias).collect();
        (order(&sc).into_iter().map(|i| lo + i).collect(), nt)
    }

    pub fn n_trees_total(&self) -> usize {
        self.depth.len()
    }
}

#[cfg_attr(feature = "stubs", pyo3_stub_gen::derive::gen_stub_pymethods)]
#[pymethods]
impl Gbdt {
    #[staticmethod]
    fn from_json(path: &str) -> PyResult<Gbdt> {
        let text =
            std::fs::read_to_string(path).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Gbdt::parse(&text).map_err(PyValueError::new_err)
    }
    #[getter]
    fn n_features_(&self) -> usize {
        self.n_features
    }
    #[getter]
    fn n_trees(&self) -> usize {
        self.depth.len()
    }

    fn predict_raw<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let sh = x.shape();
        if sh[1] < self.n_features {
            return Err(PyValueError::new_err(format!(
                "expected {} features, got {}",
                self.n_features, sh[1]
            )));
        }
        let nf = sh[1];
        let xs = x
            .as_slice()
            .map_err(|e| PyValueError::new_err(format!("array must be C-contiguous: {e}")))?;
        let out: Vec<f64> = py.detach(|| {
            xs.chunks_exact(nf.max(1))
                .map(|r| self.predict_row(r))
                .collect()
        });
        Ok(out.into_pyarray(py))
    }

    /// Same scores through the block evaluator (for tests: must equal `predict_raw` exactly).
    fn predict_raw_block<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let sh = x.shape();
        if sh[1] < self.n_features {
            return Err(PyValueError::new_err(format!(
                "expected {} features, got {}",
                self.n_features, sh[1]
            )));
        }
        let (m, nf) = (sh[0], sh[1]);
        let xs = x
            .as_slice()
            .map_err(|e| PyValueError::new_err(format!("array must be C-contiguous: {e}")))?;
        let out = py.detach(|| {
            let colv: Vec<Vec<f64>> = (0..self.n_features)
                .map(|f| (0..m).map(|r| xs[r * nf + f]).collect())
                .collect();
            let cols: Vec<&[f64]> = colv.iter().map(|c| c.as_slice()).collect();
            self.predict_cols(&cols, None, m)
        });
        Ok(out.into_pyarray(py))
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Gbdt>()
}

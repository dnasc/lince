//! Pure-Rust evaluator for CatBoost JSON models (oblivious trees, float features, RawFormulaVal).
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use serde_json::Value;

#[pyclass]
pub struct Gbdt {
    n_features: usize,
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
}

fn err(m: impl Into<String>) -> String { m.into() }

impl Gbdt {
    pub fn parse(text: &str) -> Result<Gbdt, String> {
        let v: Value = serde_json::from_str(text).map_err(|e| err(e.to_string()))?;
        let ff = v["features_info"]["float_features"].as_array().ok_or("no float_features")?;
        // float_feature_index -> (flat index, nan treatment)
        let mut map = std::collections::HashMap::new();
        let mut n_features = 0usize;
        for f in ff {
            let fi = f["feature_index"].as_u64().ok_or("feature_index")? as usize;
            let flat = f["flat_feature_index"].as_u64().ok_or("flat_feature_index")? as usize;
            let nt = f["nan_value_treatment"].as_str().unwrap_or("AsIs").to_string();
            n_features = n_features.max(flat + 1);
            map.insert(fi, (flat, nt));
        }
        if v.get("trees").is_some() { return Err(err("non-symmetric trees not supported")); }
        let trees = v["oblivious_trees"].as_array().ok_or("no oblivious_trees")?;
        let mut g = Gbdt { n_features, depth: vec![], split_off: vec![0], leaf_off: vec![0],
            feat: vec![], border: vec![], nan_gt: vec![], nan_max: vec![], fborders: vec![], pos: vec![], fp: vec![], leaves: vec![], scale: 1.0, bias: 0.0 };
        for t in trees {
            let sp = t["splits"].as_array().ok_or("splits")?;
            let lv = t["leaf_values"].as_array().ok_or("leaf_values")?;
            if lv.len() != 1usize << sp.len() { return Err(err("leaf_values size mismatch (multi-dim?)")); }
            for s in sp {
                if s["split_type"].as_str().unwrap_or("FloatFeature") != "FloatFeature" {
                    return Err(err("only FloatFeature splits supported"));
                }
                let fi = s["float_feature_index"].as_u64().ok_or("float_feature_index")? as usize;
                let (flat, nt) = map.get(&fi).ok_or("unknown feature")?;
                if nt == "Error" { /* treated like AsIs: NaN is invalid input in CatBoost */ }
                g.feat.push(*flat as u32);
                g.border.push(s["border"].as_f64().ok_or("border")? as f32);
                g.nan_gt.push(nt == "AsTrue");
            }
            for l in lv { g.leaves.push(l.as_f64().ok_or("leaf")?); }
            g.depth.push(sp.len() as u8);
            g.split_off.push(g.feat.len());
            g.leaf_off.push(g.leaves.len());
        }
        g.nan_max = vec![false; n_features];
        for (s, &f) in g.feat.iter().enumerate() { if g.nan_gt[s] { g.nan_max[f as usize] = true; } }
        g.fborders = vec![vec![]; n_features];
        for (s, &f) in g.feat.iter().enumerate() { g.fborders[f as usize].push(g.border[s]); }
        for b in g.fborders.iter_mut() { b.sort_by(|a, c| a.total_cmp(c)); b.dedup(); if b.len() > 65000 { return Err(err("too many borders")); } }
        g.pos = g.feat.iter().zip(&g.border).map(|(&f, b)| g.fborders[f as usize].partition_point(|x| x < b) as u16).collect();
        g.fp = g.feat.iter().zip(&g.pos).map(|(&f, &p)| (f as u16, p)).collect();
        let sb = &v["scale_and_bias"];
        g.scale = sb[0].as_f64().ok_or("scale")?;
        g.bias = match &sb[1] { Value::Array(a) if a.len() == 1 => a[0].as_f64().ok_or("bias")?, Value::Array(_) => return Err(err("multi-dim bias")), o => o.as_f64().ok_or("bias")? };
        Ok(g)
    }

    pub fn n_features(&self) -> usize { self.n_features }

    /// Number of borders strictly below x (NaN: 0 for Min/AsIs, u16::MAX when the feature's splits use Max).
    #[inline]
    fn bin(&self, f: usize, x: f64, nan_max: bool) -> u16 {
        let x = x as f32;
        if x.is_nan() { return if nan_max { u16::MAX } else { 0 }; }
        self.fborders[f].partition_point(|b| *b < x) as u16
    }

    /// Raw formula value: scale * sum(leaf) + bias.
    pub fn predict_row(&self, row: &[f64]) -> f64 {
        let mut bins = [0u16; 512];
        let mut heap;
        let bins: &mut [u16] = if self.n_features <= 512 { &mut bins[..self.n_features] } else { heap = vec![0u16; self.n_features]; &mut heap };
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
}

#[pymethods]
impl Gbdt {
    #[staticmethod]
    fn from_json(path: &str) -> PyResult<Gbdt> {
        let text = std::fs::read_to_string(path).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Gbdt::parse(&text).map_err(PyValueError::new_err)
    }
    #[getter]
    fn n_features_(&self) -> usize { self.n_features }
    #[getter]
    fn n_trees(&self) -> usize { self.depth.len() }

    fn predict_raw<'py>(&self, py: Python<'py>, x: PyReadonlyArray2<'py, f64>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let sh = x.shape();
        if sh[1] < self.n_features {
            return Err(PyValueError::new_err(format!("expected {} features, got {}", self.n_features, sh[1])));
        }
        let nf = sh[1];
        let xs = x.as_slice().map_err(|e| PyValueError::new_err(format!("array must be C-contiguous: {e}")))?;
        let out: Vec<f64> = py.allow_threads(|| xs.chunks_exact(nf.max(1)).map(|r| self.predict_row(r)).collect());
        Ok(out.into_pyarray(py))
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Gbdt>()
}

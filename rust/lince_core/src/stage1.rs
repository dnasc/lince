//! Stage 1: the prune model keeps the `k` best rows of each mention group, and its scores feed the
//! STAGE1 ranker columns (`Disambiguator._prune` and `Columns._stage1_columns` in Python).
use std::collections::HashMap;
use std::sync::atomic::Ordering::Relaxed;

use crate::gbdt::Gbdt;
use crate::perf;

/// The first `k` rows of `lo..hi` by (score desc, row asc); `sc` is indexed from `lo`.
fn best(sc: &[f64], lo: usize, hi: usize, k: usize) -> Vec<usize> {
    let mut o: Vec<usize> = (0..hi - lo).collect();
    o.sort_by(|&a, &b| sc[b].total_cmp(&sc[a]).then(a.cmp(&b)));
    o.into_iter().take(k).map(|i| lo + i).collect()
}

/// Kept rows of each group (all rows of a group with at most `k`), and the score of every row when
/// `all` (the STAGE1 columns). `x` is the row-major matrix, needed when `block` is off.
pub fn prune(
    pm: &Gbdt,
    colv: &[&[f64]],
    x: &[f64],
    groups: &[(usize, usize)],
    k: usize,
    block: bool,
    all: bool,
) -> (Vec<Vec<usize>>, Option<Vec<f64>>) {
    let m = groups.last().map_or(0, |g| g.1);
    let nf = colv.len();
    // every score is needed for the columns: no top-k shortcut (skip, early exit)
    let sc: Option<Vec<f64>> = if !block {
        Some(
            (0..m)
                .map(|r| pm.predict_row(&x[r * nf..(r + 1) * nf]))
                .collect(),
        )
    } else if all {
        perf::PRUNE_ROWS_TOTAL.fetch_add(m as u64, Relaxed);
        perf::PRUNE_ROWS_SCORED.fetch_add(m as u64, Relaxed);
        Some(pm.predict_cols(colv, None, m))
    } else {
        None
    };
    if let Some(sc) = sc {
        let kept = groups
            .iter()
            .map(|&(lo, hi)| best(&sc[lo..hi], lo, hi, k))
            .collect();
        return (kept, all.then_some(sc));
    }
    let skip = perf::PRUNE_SKIP.load(Relaxed);
    let early = perf::PRUNE_EARLY_EXIT.load(Relaxed);
    let kept = groups
        .iter()
        .map(|&(lo, hi)| {
            perf::PRUNE_ROWS_TOTAL.fetch_add((hi - lo) as u64, Relaxed);
            if skip || hi - lo > k {
                let (r, trees) = pm.topk_group(colv, lo, hi, k, early);
                // rows decided before all trees ran still cost a fraction of the model
                perf::PRUNE_ROWS_SCORED.fetch_add(
                    ((hi - lo) * trees / pm.n_trees_total().max(1)) as u64,
                    Relaxed,
                );
                r
            } else {
                let sc = pm.predict_cols(colv, Some(&(lo..hi).collect::<Vec<_>>()), 0);
                perf::PRUNE_ROWS_SCORED.fetch_add((hi - lo) as u64, Relaxed);
                best(&sc, lo, hi, k)
            }
        })
        .collect();
    (kept, None)
}

/// `stage1_score` and `stage1_gap` (best score of the mention minus the row's) of the stage-2 pairs.
pub fn columns(
    s1: &HashMap<(usize, i32), f64>,
    pairs: &[(usize, i32)],
    groups: &[(usize, usize)],
) -> [Vec<f64>; 2] {
    let v: Vec<f64> = pairs.iter().map(|p| s1[p]).collect();
    let mut gap = vec![0.0; v.len()];
    for &(lo, hi) in groups {
        let mx = v[lo..hi].iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        for i in lo..hi {
            gap[i] = mx - v[i];
        }
    }
    [v, gap]
}

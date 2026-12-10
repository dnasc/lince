//! Mention features shared by the GNN context tower and the fine-type MLP: `artefacts.types.mention_texts`
//! and `encode_mentions` (four L2-normalised model2vec embeddings per mention), and a dense layer.

use crate::npsum::pairwise;
use model2vec_rs::model::StaticModel;

const NEAR: usize = 6;

fn py_isspace(c: char) -> bool {
    c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)
}

/// `" ".join(s.split())`, equal to `_WS.sub(" ", s).strip()`.
fn words(s: &[char]) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for &c in s {
        if py_isspace(c) {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
        } else {
            cur.push(c);
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Window around the mention, the surface, the nearest `NEAR` words left and right (code-point offsets).
pub fn mention_texts(text: &[char], s: usize, e: usize, window: usize) -> [String; 4] {
    let n = text.len();
    let (s, e) = (s.min(n), e.min(n).max(s.min(n)));
    let mut left = &text[s.saturating_sub(window)..s];
    let mut right = &text[e..e.saturating_add(window).min(n)];
    if s > window {
        if let Some(i) = left.iter().position(|&c| c == ' ') {
            left = &left[i + 1..];
        }
    }
    if e.saturating_add(window) < n {
        if let Some(i) = right.iter().rposition(|&c| c == ' ') {
            right = &right[..i];
        }
    }
    let all: Vec<char> = left
        .iter()
        .chain(&text[s..e])
        .chain(right)
        .copied()
        .collect();
    let lw = words(left);
    let rw = words(right);
    [
        words(&all).join(" "),
        words(&text[s..e]).join(" "),
        lw[lw.len().saturating_sub(NEAR)..].join(" "),
        rw[..rw.len().min(NEAR)].join(" "),
    ]
}

fn l2(v: &mut [f32]) {
    let sq: Vec<f32> = v.iter().map(|x| x * x).collect();
    let norm = pairwise(&sq).sqrt().max(1e-12);
    for x in v.iter_mut() {
        *x /= norm;
    }
}

/// (n, 4 * d) typer / tower input. `window_vecs`: the dense stage's context vectors when they are the
/// same window with the same model (row i = mention i), else the window is encoded here.
pub fn encode(
    model: &StaticModel,
    text: &str,
    mentions: &[(usize, usize)],
    window: usize,
    window_vecs: Option<&[f32]>,
) -> Vec<f32> {
    let chars: Vec<char> = text.chars().collect();
    let d = model.dim();
    let mut x = vec![0f32; mentions.len() * 4 * d];
    for (i, (row, &(s, e))) in x.chunks_mut(4 * d).zip(mentions).enumerate() {
        let parts = mention_texts(&chars, s, e, window);
        for (k, (out, t)) in row.chunks_mut(d).zip(&parts).enumerate() {
            if k == 0 {
                if let Some(w) = window_vecs {
                    out.copy_from_slice(&w[i * d..(i + 1) * d]);
                    continue;
                }
            }
            out.copy_from_slice(&model.encode_single(t));
            l2(out);
        }
    }
    x
}

/// `x @ w + b` with `w` row-major (inputs x outputs), float32 as numpy.
pub struct Layer {
    pub w: &'static [f32],
    pub b: &'static [f32],
    pub inp: usize,
    pub out: usize,
}

impl Layer {
    pub fn forward(&self, x: &[f32], n: usize) -> Vec<f32> {
        let (ni, no) = (self.inp, self.out);
        let mut y = vec![0f32; n * no];
        // four rows per pass over the weights
        for r0 in (0..n).step_by(4) {
            let rows = (n - r0).min(4);
            let (head, _) = y[r0 * no..].split_at_mut(rows * no);
            let mut outs: Vec<&mut [f32]> = head.chunks_mut(no).collect();
            for k in 0..ni {
                let wr = &self.w[k * no..(k + 1) * no];
                for (r, o) in outs.iter_mut().enumerate() {
                    let xv = x[(r0 + r) * ni + k];
                    for (oj, &wj) in o.iter_mut().zip(wr) {
                        *oj += xv * wj;
                    }
                }
            }
        }
        for row in y.chunks_mut(no) {
            for (v, &b) in row.iter_mut().zip(self.b) {
                *v += b;
            }
        }
        y
    }
}

/// GNN context tower: gelu (tanh form) between two layers, rows L2-normalised.
pub fn tower(l1: &Layer, l2_: &Layer, x: &[f32], n: usize) -> Vec<f32> {
    // python floats are rounded to float32 by numpy
    const C0: f32 = 0.797_884_560_8_f64 as f32;
    const C1: f32 = 0.044_715_f64 as f32;
    let mut h = l1.forward(x, n);
    for v in h.iter_mut() {
        let t = *v;
        *v = 0.5 * t * (1.0 + (C0 * (t + C1 * t.powf(3.0))).tanh());
    }
    let mut v = l2_.forward(&h, n);
    for row in v.chunks_mut(l2_.out) {
        l2(row);
    }
    v
}

/// Fine-type MLP: relu, then a sigmoid over the type vocabulary (logits clipped to +-30).
pub fn typer(l1: &Layer, l2_: &Layer, x: &[f32], n: usize) -> Vec<f32> {
    let mut h = l1.forward(x, n);
    for v in h.iter_mut() {
        *v = v.max(0.0);
    }
    let mut z = l2_.forward(&h, n);
    for v in z.iter_mut() {
        *v = 1.0 / (1.0 + (-v.clamp(-30.0, 30.0)).exp());
    }
    z
}

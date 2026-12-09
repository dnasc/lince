# GBDT / model2vec inference from Rust: notes (2026-12-08)

Crate data came from the crates.io API and GitHub on 2026-12-08. Items marked **UNVERIFIED** were not tested or confirmed.

## 1. CatBoost from Rust

| Option | Version / last release | License | Native lib | Notes |
|---|---|---|---|---|
| `catboost-rust` (aryehlev, community) | 0.4.0, 2026-04-19; ~20.7k total / ~5.3k recent downloads; 6 stars; repo last push 2026-07 | Apache-2.0 | Yes, libcatboostmodel (C API). The README says it downloads prebuilt CatBoost binaries at build/run time. Linux, macOS and Windows are claimed. | Safe wrapper with float, cat, text and embedding features, `load_buffer_zero_copy`, and a `gpu` feature. Defaults to CatBoost 1.2.9+. macOS arm64 is **UNVERIFIED**. The runtime download is awkward for hermetic builds and for a PyO3 wheel, because you must ship or locate the dylib/so. |
| Official `catboost` crate (`catboost/catboost` repo, `catboost/rust-package`) | In-repo version 0.1.0, not on crates.io. CatBoost itself is 1.2.10, released 2026-02-19. | Apache-2.0 | Yes. `catboost-sys` wraps libcatboostmodel through bindgen. You build or provide the library yourself, with `static-link` and `gpu` features. | It requires a CMake build environment and bindgen. Packaging is painful. |
| `catboost` on crates.io (wafer-inc) | 0.1.3, 2025-04-06; ~5.5k downloads; ~174 recent | not checked | Likely a fork of the official sys crate. | Low activity. **UNVERIFIED** details. |
| Hand-written evaluator from `save_model(format="json")` | n/a | n/a | None, pure Rust | See below. |

Other export formats:
- **cpp / python**: code generation. It is not suitable for loading at runtime. Not recommended.
- **onnx**: see section 2.
- **coreml**: Apple only. Not useful.
- **cbm**: the native format. It is read only by libcatboostmodel.

### JSON export (oblivious trees)
Source: `catboost/libs/model/model_export/json_model_helpers.cpp` and the CatBoost docs.
- Top-level keys: `features_info.float_features[]`, each with `feature_index`, `flat_feature_index`, `borders[]`, `has_nans` and `nan_value_treatment`. Also `oblivious_trees[]` (or `trees` for non-symmetric trees), `scale_and_bias` and `model_info`.
- Each oblivious tree has `splits[]` (one per level, each with `float_feature_index`, `border` and `split_index`), `leaf_values[]` (2^depth values) and `leaf_weights[]`.
- With no categorical features, every split is a float split, which makes this simple.

Evaluator algorithm, about 100 to 200 lines of Rust with `serde_json`:
1. Cast each input feature to f32.
2. For each tree, compute `idx = sum over i of ((x[feat_i] > border_i) as usize) << i`.
3. Add `leaf_values[idx]`, accumulating in f64.
4. Return `scale * sum + bias`.
5. For `RawFormulaVal` apply no sigmoid. For the probability, apply `1/(1+exp(-x))`.

Precision:
- Borders are f32 values. The JSON writer uses CatBoost's own precision helper (`WriteJsonWithCatBoostPrecision`, about 9 significant digits for floats). It should round-trip f32 exactly, but this is **UNVERIFIED**. Parse the borders as f32.
- Leaf values are f64 and are written as JSON doubles. **UNVERIFIED**: whether the writer uses full 17-digit precision. It is probably enough for 1e-12 agreement, but you must check.
- The `>` comparison is done in f32 against f32 borders, so the tree decisions should be bit-identical.
- The remaining risk is the summation order and precision in the CatBoost CPU applier. The Python `predict` uses the same f64 accumulation, but SIMD or unrolled order could differ by about 1e-15.
- Check these before relying on them: the bit order of `splits` versus `idx` (the first listed split is bit 0, as I read the code, but verify it) and NaN handling (`nan_value_treatment`).
- **Mandatory step**: write a golden test that compares the evaluator against `model.predict(..., "RawFormulaVal")` on 100k or more real rows, and assert `max|diff| < 1e-9`. Bit-for-bit equality is plausible but unproven.

Speed: 1500 trees at depth 6 is about 1500 × 6 comparisons per row. That is microseconds per row, which is competitive with libcatboostmodel for single rows. For batches, loop in row-major order with a flat `Vec<f32>` of borders and a flat leaf array. Rayon is optional.

## 2. ONNX route
- CatBoost's ONNX export (`save_model(format="onnx")`) emits ONNX-ML `TreeEnsembleClassifier` for classification and `TreeEnsembleRegressor` for regression. For binary Logloss, the classifier output includes class probabilities and labels, with `post_transform` LOGISTIC. Getting the raw logit means post-processing or patching the graph. **UNVERIFIED**: the exact graph.
- Thresholds and weights are f32 in ONNX. Leaf values are therefore truncated to f32, so exact parity at 1e-12 is not possible. Expect about 1e-6 relative error.
- `tract-onnx` 0.23.11 (2026-11-27, MIT OR Apache-2.0, pure Rust, ~4.9M downloads). The source (`onnx/src/ops/ml/`) registers `category_mapper`, `linear_classifier`, `linear_regressor`, `normalizer` and `tree_ensemble_classifier`. **There is no `TreeEnsembleRegressor`.** The classifier supports the BRANCH_LEQ, LT, GTE, GT, EQ and NEQ modes. Post transforms PROBIT and SOFTMAX_ZERO are unsupported. A binary Logloss CatBoost model may work through the classifier, but a raw-score model would not. Actual loading of a CatBoost-exported graph is **UNVERIFIED**.
- `ort` 2.0.0-rc.15 (2026-10-19, MIT OR Apache-2.0, ~30M downloads). It binds onnxruntime, a C++ shared library (downloaded or static linked via features). It supports macOS arm64 and Linux, and supports the full ML ops. The cost is a heavy dependency and f32-only parity.
- Verdict: ONNX is more machinery than a 200-line evaluator, and it is less exact.

## 3. Non-CatBoost options

| Lib | Version / date | License | Downloads | Native dep | Train? | Notes |
|---|---|---|---|---|---|---|
| `lightgbm3` | 1.0.11, 2026-09-08 | MIT | 207k total / 47k recent | Yes, builds LightGBM C++ with CMake and OpenMP. | Yes, via the C API | The most active Rust LightGBM crate. The older `lightgbm` crate (0.2.3, 2021) is dead. macOS needs libomp. |
| LightGBM text model parsed by hand | n/a | n/a | n/a | None | No | The format is simple. Accuracy: LightGBM is f64 throughout. |
| `gbdt` (gbdt-rs) | 0.1.3, 2024-01-24 | Apache-2.0 | 101k | None | Yes (pure Rust) | Loads XGBoost models. Low maintenance. |
| `xgboost` crate | 0.1.4, 2019-03-05 | MIT | 13k | Yes (C++) | n/a | Abandoned. Parsing the XGBoost JSON by hand is an option. |
| `treelite` crate | 0.1.3, 2021-09-27 | not checked | 10.8k | Yes | n/a | Abandoned. |
| `perpetual` | 2.5.0 stable, 3.0.0-rc.2 on 2026-04-02 (latest stable release 2026-11-11) | Apache-2.0 | 63k | None, pure Rust with a Python package | Yes, with a Rust core and Python bindings | A GBDT that needs no hyperparameter tuning. It uses a budget parameter. Its accuracy claims are the vendor's own and are **UNVERIFIED**. |
| `forust-ml` | 0.8.1, 2026-11-12 | listed as non-standard on crates.io (the repo has an Apache-2.0 LICENSE file; confirm) | 115k | None | Yes, with Python bindings | XGBoost-like (histogram, level-wise). |
| `treeboost` | 0.1.2 | n/a | 273 | None | Yes | Too new and small. |

Accuracy expectations on about 400k rows, 30 features, binary classification:
- CatBoost's symmetric trees and ordered boosting usually give the best out-of-the-box results on small tabular data. LightGBM and XGBoost, tuned, are typically within about 0.1 to 0.5 AUC points, and often the same.
- Perpetual and forust are not benchmarked here. Retrain and compare on your own validation set before switching. **UNVERIFIED**.
- Switching the model changes scores. Thresholds and calibration downstream would need revalidating.

## 4. model2vec in Rust
- `model2vec-rs` 0.6.0, published 2026-12-04. About 699k downloads, with 547k recent. Repo: MinishLab/model2vec-rs. It is the official Rust implementation. License is MIT (the crates.io metadata says "non-standard" because it uses `license-file`).
- API: `StaticModel::from_pretrained(repo_or_path, token: Option<&str>, normalize: Option<bool>, subfolder: Option<&str>)`. The first argument is either a Hugging Face repo id or a local directory. Then `model.encode(&[String]) -> Vec<Vec<f32>>`, `encode_with_args(...)` for max length and batch size, and `encode_flat` for one contiguous `Vec<f32>`.
- Offline: `from_pretrained` with a local directory works. The `local-only` feature drops the hub dependency, and `from_bytes`, `from_owned`, `from_borrowed` and `from_shared` load from memory. Files needed: `tokenizer.json`, `model.safetensors` and `config.json`.
- Also supports f32, f16 and int8 weights, plus `quantize_int8()`.
- Build notes: edition 2024, MSRV 1.88. The default features are `onig` and `hf-hub`, and `onig` needs a C compiler. `fancy-regex` is a pure-Rust alternative.
- Python bindings also exist (`pip install model2vec-rs`).
- Risk: parity with the Python `model2vec` output (tokenization, truncation, normalization) must be tested on real texts. Compare embeddings with a tolerance of about 1e-6. Whether `minishlab/potion-base-8M` loads fine is **UNVERIFIED**, but it is the standard format.

## Recommendations

(a) **Fastest path to exact parity with the existing CatBoost models:** write the hand-written evaluator from `save_model(format="json")`, which is pure Rust with no shared library. Add a golden-file test against `predict(..., "RawFormulaVal")` on real data. Check `max|diff|`, the split bit order and NaN handling. Use `catboost-rust` 0.4.0 only as a reference or fallback, because it is the quickest way to get exact numbers from the real C library. The cost is a runtime download of libcatboostmodel and extra packaging work. A good plan is to ship the evaluator and use `catboost-rust` only in a dev test or CI check.

(b) **Best long-term option if CatBoost is dropped:** `lightgbm3` is the most proven choice, but it brings a C++/OpenMP build. For pure Rust, training and inference with no native dependency, `forust-ml` or `perpetual` are the candidates. Neither has an accuracy track record on your data, so benchmark both against CatBoost and LightGBM before deciding. Keep training in Python, export a simple format, and use a small Rust evaluator. That keeps the inference path independent of any GBDT library, and a tree-ensemble evaluator stays at a few hundred lines. Staying on CatBoost for training with the JSON evaluator is the lowest-risk option overall.

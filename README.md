# Adaptive Regression (AR)

Adaptive Regression (AR) is an interpretable kernel Super Learner for tabular **regression**. It was developed for
regression only, with one aim: an accurate estimator whose full prediction function can be read. Every prediction is the exact sum of
feature and feature-subset terms. The terms come from the deployed model itself, not from a surrogate or a sampled
approximation.

This repository holds the Python package `adaptive-regressor`, the engine of the two TabArena entries:

| entry | name | budget per fit |
|---|---|---|
| `AR_StandardR` | Adaptive Regression (Standard + R) | up to 3 600 s |
| `AR_Fast` | Adaptive Regression (Fast) | up to 300 s |

## Install

AR needs one CUDA GPU, for the fit and for the prediction, and Python 3.11 to 3.13. There is no CPU mode.

```bash
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130   # Windows only; Linux wheels have CUDA
pip install "adaptive-regressor @ git+https://github.com/atharvajpatel/Adaptive-Regression.git"
python -c "import adaptive_regressor as A; print(A.check_install())"            # expect 109
```

No CUDA toolkit is necessary: torch compiles the fp64 kernels at run time (NVRTC).

## What Adaptive Regression is

- **A library of members.** Each member is fitted on 5 internal out-of-fold folds of the training rows.
- **A convex stack.** Non-negative least squares on the out-of-fold predictions gives the member weights. The
  prediction is clipped to the range of the training target.
- **An anytime runner.** It schedules the members inside the time budget.

| member | what it is | entries |
|---|---|---|
| E1 | Linear: ridge on one-hot and standardized numerics | both |
| E2 | Additive splines (only when the rule FIRE_E2 fires) | both |
| E3 | Pairwise interactions: hinge splines, main effects and all pairs | `AR_StandardR` (size gate) |
| E4 | Step kernel, all orders | both |
| E5 | Step kernel, pairs (order <= 2) | both |
| E6 | Spline kernel, pairs (order <= 2) | both |
| E7 | Smooth kernel, all orders | both |
| E8, E9 | Piecewise by clusters (k-means regions, box fallback): E8 step kernel, E9 smooth kernel | both (n >= 6 000) |
| E10, E11 | Piecewise by one feature (quartile regions): E10 step kernel, E11 smooth kernel | both (n >= 6 000) |
| E12 | Rules: ridge on CatBoost depth-4 leaf rules. CatBoost proposes the rules at fit time and is never called at prediction time | `AR_StandardR` |

A number after `@` is the count of kernel landmarks, for example `E4@2048`.

**A note on the name HAR.** E4 to E11 use Highly Adaptive Ridge (HAR), a kernel method. HAR is one component of AR, not
its name. The engine code and the fitted files use `har` in module names, file names and keys. These names stay, because
the engine is the benchmarked code, byte for byte.

## Interpretability

"Interpretable" has a precise meaning here:

- The model is **exactly decomposable** into feature and feature-subset terms. The terms add up to the prediction, up
  to floating-point rounding.
- The piecewise members (E8 to E11) have one exact decomposition per region. The prediction switches between regions
  at fixed cut points.
- `adaptive_regressor.explain` returns the terms, and the exact response of the prediction along one feature.

How complex are the fitted models? We measured the 26 models behind the scores below
([full report](docs/COMPLEXITY.md)):

- The terms add up to the stored test predictions to 1.1e-9 relative or better, for every member type (up
  to 500 test rows checked per model).
- Main effects and pairs alone reproduce the full model with an R² of at least 0.91 on 11 of the 13 tasks (median 0.979
  for Standard + R and 0.994 for Fast).
- The two exceptions are `physiochemical_protein` (0.55) and `wine_quality` (0.66), both Standard + R. Those models use
  higher-order interactions, and a plot of main effects and pairs does not show the whole model.

![Learned functions on healthcare_insurance_expenses](docs/figures/fig_healthcare.png)

Limits. A model has many stored terms, and on data with many features a person cannot read all of them. A term shows
what the model computes; it is not a causal effect. AR gives no prediction intervals.

## Results on TabArena-Lite (regression)

13 regression tasks, first split, official pipeline, default configuration, no imputation. Elo is set so that the
default random forest has 1000; the intervals are 95 % from 200 bootstrap rounds. This is a local run of the official
code, not an official leaderboard placement.

| method | Elo | 95 % interval |
|---|---|---|
| RealMLP (tuned + ensemble) | 1720 | [1669, 1808] |
| LightGBM (tuned + ensemble) | 1583 | [1502, 1648] |
| CatBoost (tuned + ensemble) | 1548 | [1468, 1633] |
| CatBoost (default) | 1428 | [1296, 1519] |
| **Adaptive Regression (Standard + R)** | **1386** | [1215, 1490] |
| LightGBM (default) | 1212 | [1096, 1274] |
| EBM (tuned + ensemble) | 1196 | [953, 1360] |
| RandomForest (tuned + ensemble) | 1172 | [1002, 1272] |
| **Adaptive Regression (Fast)** | **1154** | [964, 1286] |
| APLR (tuned + ensemble) | 1092 | [921, 1203] |
| RandomForest (default) | 1000 | [856, 1072] |

Adaptive Regression (Standard + R) has a lower RMSE than tuned and ensembled EBM on 12 of the 13 tasks, and than tuned and ensembled
LightGBM on 3 of 13. The intervals are wide, because there are only 13 tasks. Median fit time: 1 026 s (Standard + R)
and 135 s (Fast). Files: [`results/`](results/).

**Development history.** Earlier AR versions were scored on this Lite split during development. Each version was
frozen before its score, and changes were chosen on development splits of the training rows. The Lite split is
therefore not untouched, and these numbers can be optimistic for new data.

### Reproduce

Install TabArena with the Adaptive Regression system (`tabarena/systems/adaptive_regression`) and this package in one environment. Then:

```bash
python -P scripts/run_tabarena_lite.py --out output/lite --dry-run   # 26 jobs: 13 tasks, 2 entries
python -P scripts/run_tabarena_lite.py --out output/lite
```

Reported hardware: NVIDIA RTX 5070 Laptop GPU (12 GB), 8 threads of an AMD Ryzen AI 9 465, 12 GB of RAM per fit,
Windows 11. The two entries took 2.76 h and 0.43 h of fit time.

## Use

The TabArena wrapper drives the engine. To use the engine directly:

```python
import adaptive_regressor

adaptive_regressor.ENGINE_FILE   # run as: python -u ENGINE_FILE fit <work_dir>
adaptive_regressor.AR_ROOT      # cfg["har_root"] of a fit
pred = adaptive_regressor.load_predictor(work_dir).predict(X)
```

A fit reads `X.parquet`, `y.npy` and `fit_config.json` (budget, threads, GPU, seed) from `<work_dir>`, and writes the
model to the same folder. [`examples/explain_diamonds.py`](examples/explain_diamonds.py) shows a full fit and the
export of one feature's response.

- **Inductive.** Each row goes through fitted row-wise maps only. A row predicted alone or in a batch gives the same
  value up to floating-point rounding (about 1e-10 relative at most in our tests).
- **Two predictors.** `"fast"` (default) and `"frozen"` give bitwise equal predictions on the same batch.
- **Portable.** A work dir holds relative paths only. It can move between folders, and between Windows and Linux.
  Member files can hold the install path of the machine that fitted them; check this before you share a model.

## Explanations (`adaptive_regressor.explain`)

The subpackage `adaptive_regressor.explain` reads a finished work dir and gives exact explanations. It does not
change the fit, the members or the predictions. It does not change any file of the work dir.

```python
from adaptive_regressor import explain

ex = explain.load(work_dir)                    # CPU; reads final.json, data.pkl, member files, rules.pkl
r = ex.explain(X)                              # stack-level parts; r["recon"] == r["pred"] up to rounding
ex.explain_subset(X, ("carat", "clarity"), kind="purified")   # one named subset ("raw": anchor t = 0)
ex.explain_feature(X, "carat")                 # C_a and R_a per member and region (overlapping; additive=False)
ex.feature_function("carat", x)                # g_a(t; x_-a) of the deployed prediction on a breakpoint grid
ex.feature_breakpoints("carat", x)             # knots, rule thresholds, region switches, clip crossings
ex.delta("carat", 1.2, 0.8, x)                 # yhat(1.2, x_-a) - yhat(0.8, x_-a), split by member
ex.export_feature("carat", x)                  # one feature's risk-score function as a JSON-ready dict
ex.save_feature("carat", x, out_dir)           # the same, written to <out_dir>/carat.json and carat_grid.csv
```

Model: score s(x) = b0 + sum_j w_j m_j(x), prediction yhat = clip(s, y_min, y_max). The clip part
Delta_clip = yhat - s is reported separately. AR is exactly decomposable into feature and feature-subset terms.
Members with regions (E8 / E9 box, E10 / E11) are piecewise functions: each region has its own exact decomposition, and the
prediction switches between regions at fixed cut points. We call them piecewise (region) members.

Members and their exact terms:

| member | form | terms |
|---|---|---|
| E1 | ridge on one-hot and standardized numerics (mean of the fold models) | main effects |
| E4, E5, E6, E7 (also the landmark ladder rungs) | Nystrom kernel ridge | all subsets (E5, E6: order <= 2) |
| E8 / E9 box, E10 / E11 | piecewise (region) members: one kernel member per region | per region, as the kernel member |
| E2 | additive cubic splines, mean of the 5 outer-fold models | main effects |
| E3 | hinge (degree-1) splines, main effects and all pairs, full-data refit | main effects and pairs |
| E12 | ridge on leaf rules (`AR_StandardR`) | all rule subsets |

Four views. Keep them apart.

| view | what | adds up to |
|---|---|---|
| 1. raw subset terms F^raw_S | the kernel expansion with anchor t = 0; the rule member's own F_S; the E2 and E3 members' own components | the member value (sum over all S) |
| 2. purified subset terms F_S | functional-ANOVA terms under mu = product of the training marginals (one-hot levels kept together) | the score (intercept + every S once); `explain` uses this view |
| 3. feature aggregates C_a, R_a | all purified (C_a) or raw (R_a) terms that contain feature a | nothing: they overlap. An interaction {a, b} is in C_a and in C_b. Do not add C_a or R_a over features |
| 4. conditional response g_a(t; x_-a) | the deployed prediction along a with x_-a fixed, incl. the region switches, stack weights and clip | not a decomposition; a model-predicted change, not a causal effect |

Piecewise (region) members (E8 / E9 box, E10 / E11): views 1 to 3 give the terms of the region that is active at x. The
region can change with a. That change shows only in view 4 and in the breakpoints.

Hardware and inputs:

- The explanation runs on CPU torch. It does not need CUDA: the load maps the CUDA tensors of the member files to
  CPU. The fit still needs CUDA, and `load_predictor` still needs CUDA to predict. `Explainer.evaluate` recomputes
  the prediction from the stored coefficients for the explanation only. It is not a supported predictor.
- The load reads `data.pkl` (the training rows, a pandas pickle) for the reference measure mu. Use a pandas
  version that reads the pickle of the fit (the same major version as the fit).
- Every member type that `AR_StandardR` and `AR_Fast` can fit is supported. The load raises
  `NotImplementedError` for a training-mean model (nothing to explain) and for structures that these entries do
  not fit: E15 rule ensembles and soft E8 / E9 zones.

Verification. View 4 equals the frozen GPU predictor on about 82 000 grid
points (diamonds 9/9, QSAR_fish 6/6, superconductivity 81/81, QSAR-TID-11 1024/1024 features), max relative error
2.3e-8 (max absolute error 2.5e-6 on diamonds, prediction sd about 2 300). The grids include both sides of every
knot, rule threshold, region switch and clip crossing.

E2 and E3 (package code, `explain/_ga2m.py`; tests in `tests/test_explain.py`). Four `AR_StandardR` fits on
the training rows of TabArena-Lite tasks (E3 weight 0.57, 0.045 and 0.034; E2 weight 0.12). On each member,
the raw terms and the purified terms each add up to the member's own prediction to 1.1e-15 relative (E2 and
E3, also the members with weight 0). The stack reconstruction equals the deployed prediction (fast and frozen
predictor, GPU) to 7.6e-13 relative. The purified main effects have mean 0 under mu to 5.6e-13 (absolute).

Cost (CPU, 4 threads, research measurements): load 1 s (QSAR_fish) to 160 s (diamonds Standard + R); one
`explain_feature` call 0.01 s to 12 s; one grid point of `feature_function` < 1 ms to 0.3 s.

Example: `examples/explain_diamonds.py` fits AR on the diamonds training rows (GPU) and exports the response
function of one feature (CPU).

## What a fit depends on

AR uses an anytime runner, so the set of fitted members can depend on the machine:

- the wall time against the budget;
- the fp64 speed of the GPU, measured once per machine (it sets the admission and the solver of E3);
- the VRAM, and the memory budget (`ram_gb`; without one, the RAM of the machine).

None of these inputs holds data or labels. In two full runs on the same laptop, 25 of the 26 fits chose the same
members, and their RMSE agreed to 1e-7 relative or better. The exception was `AR_Fast` on `houses`: one member no
longer fitted in the 300 s budget, and the RMSE changed by 2.0 %. E3 is fitted on the GPU and is not bitwise
reproducible.

## Files written outside the work dir

Only caches. None holds data or labels.

- Python and numba caches in the `__pycache__` folders of the installed package.
- Compiled GPU kernels: `AR_CUBIN_CACHE` if set, else the user cache folder (`adaptive_regressor/cubin`).
- The measured GPU speed, one key per machine (`<node name>|cuda:<GPU name>`), in
  `_frozen/core/runs/logs/r28/A/hostbench.json` of the installed package. If that file is read-only, the engine uses
  the stored value of the authors' laptop.

## Repository layout

| path | content |
|---|---|
| `src/adaptive_regressor/_frozen/` | the engine, byte for byte as benchmarked; `MANIFEST.json` holds the sha256 of each file |
| `src/adaptive_regressor/_fast/` | the fast prediction kernels |
| `src/adaptive_regressor/explain/` | exact explanations (read-only, CPU) |
| `docs/` | complexity report and figures |
| `results/` | TabArena-Lite result tables |
| `scripts/` | the TabArena-Lite run |
| `tests/`, `tools/` | CPU unit tests; GPU checks of the two predictors |

`check_install()` compares each engine file with its sha256. `.gitattributes` turns off line-ending conversion for
this reason. `_frozen/` also holds development runners that the fit path imports. Some of them name datasets, but a
fit never calls that code, and the engine receives no dataset name, task id or fold.

```bash
pip install pytest ruff
python -m pytest -q tests      # CPU; the explanation tests skip without a fitted model (see tests/test_explain.py)
ruff check src tests
```

## License

MIT (see `LICENSE`). About 15 lines come from scikit-learn (BSD-3-Clause); see `THIRD_PARTY_NOTICES.md`.

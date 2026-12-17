r"""Example: fit Adaptive Regression (AR) on the diamonds TRAINING rows, then export the exact risk-score function of one feature.

Two steps. Run them in separate processes.

1. fit (needs one CUDA GPU): read the diamonds data, keep the rows of the training split only, and fit AR
   (default: the Fast tier, 300 s budget) with the packaged engine.

       python explain_diamonds.py fit --data <folder> --work <work_dir>

   <folder> holds data.parquet (the column "__target__" is the target) and split_r0f0.npz (key "train": the row
   numbers of the training split). The script cuts the frame to the training rows at once. It does not use the
   test rows.

2. explain (CPU; CUDA is not needed): load the work dir, take one training row as the observation x, and export the
   conditional response g_a(t; x_-a) of one feature with its breakpoints and terms.

       python explain_diamonds.py explain --work <work_dir> --feature carat --out <folder>

   Output: <folder>/<feature>.json (full export) and <folder>/<feature>_grid.csv (the response on the grid).

The explanation reads data.pkl of the work dir (the training rows, a pandas pickle). Use the same pandas major
version for the fit and the explanation.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time


def cmd_fit(a):
    import numpy as np
    import pandas as pd

    import adaptive_regressor as A

    n_files = A.check_install()
    tr = np.load(os.path.join(a.data, "split_r0f0.npz"))["train"]
    df = pd.read_parquet(os.path.join(a.data, "data.parquet")).iloc[tr].reset_index(drop=True)  # training rows only
    X, y = df.drop(columns="__target__"), df["__target__"].to_numpy(float)
    del df
    os.makedirs(a.work, exist_ok=True)
    X.columns = [str(c) for c in X.columns]
    X.to_parquet(os.path.join(a.work, "X.parquet"))
    np.save(os.path.join(a.work, "y.npy"), y)
    # fit_config.json: the same keys and defaults as the TabArena wrapper (tabarena/systems/adaptive_regression/system.py)
    t0 = time.time()
    budget = 300.0 if a.tier == "fast" else 3600.0
    margin = max(10.0, 0.04 * budget)
    rules = a.tier == "standard"
    threads = int(os.environ.get("LEASE_THREADS") or a.threads)
    cfg = {
        "t_entry": t0,
        "deadline_epoch": t0 + budget - margin,
        "regime": a.tier,
        "har_hard_s": budget - margin - 15.0,
        "threads_har": threads,
        "threads_rules": threads,
        "rules": rules,
        "rule_impl": "r35_rules7",
        "rule_e": False,
        "rule_mode": "sequential",
        "rule_gpu": rules,
        "min_rule_s": 30.0,
        "gpu": True,
        "kcache": True,
        "vram_gb": os.environ.get("LEASE_VRAM_GB") or a.vram_gb,
        "ram_gb": float(a.ram_gb),
        "seed": 0,
        "n_folds": 5,
        "har_root": str(A.AR_ROOT),
    }
    with open(os.path.join(a.work, "fit_config.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    print(
        f"fit: {len(X)} training rows, {X.shape[1]} features, tier {a.tier}, {n_files} engine files checked", flush=True
    )
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    with open(os.path.join(a.work, "driver.log"), "w") as fh:
        rc = subprocess.call(
            [sys.executable, "-u", str(A.ENGINE_FILE), "fit", a.work],
            env=env,
            stdout=fh,
            stderr=subprocess.STDOUT,
            cwd=a.work,
        )
    bad = A.install_errors(a.work)
    final = os.path.join(a.work, "final.json")
    if rc != 0 or bad or not os.path.exists(final):
        raise SystemExit(f"fit failed: exit {rc}; install errors {bad[:3]}; see {a.work}/driver.log")
    with open(final) as fj:
        fin = json.load(fj)
    w, names = fin["stack"]["w"], fin["names"]
    print(
        f"fit done in {time.time() - t0:.0f} s; stack weights:",
        {n: round(float(v), 4) for n, v in zip(names, w) if v},
        flush=True,
    )


def cmd_explain(a):
    import numpy as np
    import pandas as pd

    from adaptive_regressor import explain

    t0 = time.time()
    ex = explain.load(a.work)
    t_load = time.time() - t0
    X = pd.read_parquet(os.path.join(a.work, "X.parquet"))
    x = X.iloc[[a.row]].reset_index(drop=True)
    print(f"load {t_load:.1f} s; features {ex.feature_names}; stack {ex.stack_weights}", flush=True)

    # stack-level parts (view 2): they add up to the prediction
    t0 = time.time()
    r = ex.explain(x, all_subsets=False)
    print(
        f"explain 1 row {time.time() - t0:.1f} s: pred {r['pred'][0]:.6f} = recon {r['recon'][0]:.6f} "
        f"(b0 {r['b0']:.4f}, delta_clip {r['delta_clip'][0]:.4g})",
        flush=True,
    )
    for p in r["parts"]:
        if p["mask"][0]:
            print(
                f"  {p['member']:<22} {p['gate']:<16} intercept {p['intercept'][0]:12.4f}  "
                f"mains {p['mains'][0].sum():12.4f}  pairs {sum(v[0] for v in p['pairs'].values()):10.4f}  "
                f"rest {p['rest'][0]:10.4f}"
            )

    # one feature: export of the risk-score function (views 3 and 4)
    t0 = time.time()
    pj, pc = ex.save_feature(a.feature, x, a.out, mode=a.mode)
    t_exp = time.time() - t0
    with open(pj) as fj:
        out = json.load(fj)
    resp, bp, terms = out["response"], out["breakpoints"], out["terms"]
    print(f"\nfeature {a.feature} at x (row {a.row}): x_a = {out['x'][a.feature]}, pred {out['pred']:.6f}")
    print(
        f"  terms that contain {a.feature} (view 3, overlapping; do not add over features):"
        f" C_a {terms['total_C_a']:.6f}, R_a {terms['total_R_a']:.6f}"
    )
    for p in terms["parts"]:
        print(
            f"    {p['member']:<22} {p['gate']:<16} w {p['weight']:.4f}  C_a {p['C_a']:12.6f}  R_a {p['R_a']:12.6f}"
            + (f"  rules {p['n_rules']}" if "n_rules" in p else "")
        )
    print(
        f"  breakpoints: {len(bp['knots'])} knots, {len(bp['rule'])} rule thresholds, "
        f"{len(bp['routing'])} router/box switches, {len(bp['clip'])} clip crossings"
    )
    for b in bp["routing"][:6]:
        states = f" ({b['from_state']} -> {b['to_state']})" if "from_state" in b else ""
        print(f"    {b['member']}: {b['kind']} at {b['raw']:.6g}{states}")
    g = np.asarray(resp["grid"], float)
    p = np.asarray(resp["pred"])
    print(
        f"  response g_a(t; x_-a) (view 4): {len(g)} grid points, t in [{g.min():.4g}, {g.max():.4g}], "
        f"pred in [{p.min():.4f}, {p.max():.4f}], clipped points {resp['clipped']}"
    )
    for q in np.linspace(0, len(g) - 1, 9).round().astype(int):
        print(f"    t = {g[q]:10.5g}   pred = {p[q]:12.4f}")
    print(f"  export {t_exp:.1f} s; wrote {pj} and {pc}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--data", required=True)
    f.add_argument("--work", required=True)
    f.add_argument("--tier", choices=("fast", "standard"), default="fast")
    f.add_argument("--threads", type=int, default=8)
    f.add_argument("--ram-gb", type=float, default=12.0)
    f.add_argument("--vram-gb", default="10")
    e = sub.add_parser("explain")
    e.add_argument("--work", required=True)
    e.add_argument("--feature", default="carat")
    e.add_argument("--row", type=int, default=0)
    e.add_argument("--mode", choices=("full", "coarse"), default="full")
    e.add_argument("--out", required=True)
    a = ap.parse_args()
    cmd_fit(a) if a.cmd == "fit" else cmd_explain(a)


if __name__ == "__main__":
    main()

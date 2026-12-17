"""Integrated predictor equivalence test (freeze addendum A1). One command, GPU needed:

    python -P eq_integrated.py <fixtures_dir> <out.json> [--strict-ref]

For each fixture (<fixtures_dir>/<name>/ with fixture.json, work/, X_pred.parquet, ref_pred.npy, ref_1row.npy):
load the packaged frozen predictor (predictor="frozen") and the packaged default predictor (predictor="fast") from
the same fitted work dir, and compare them on the SAME batch, bit for bit:
  full (X_pred), 1 row (row 0), 1000 rows resampled with replacement (seed 0), full shuffled (seed 1),
  repeat call (full again, each predictor's second call).
Also: frozen full vs ref_pred.npy and frozen 1 row vs ref_1row.npy (the fixture build, frozen wrapper);
the TabArena wrapper path (AdaptiveRegressionSystemModel.pre_predict + predict, predictor "fast") vs frozen; pickling the wrapper
while its predictor is live (the predictor must not be in the pickle). Times: init (load), first and warm full call.
The frozen predictor runs first in each process (the cold call); the fast first call follows in a warm CUDA
context, so it is not a cold-process time (see REPORT_numeric.md section 2 for cold processes).
Portability: the fitted work dir is also loaded through ``portable_work_dir(work, sep="/")`` (the view Linux
uses for a Windows-fitted ``final.json``) and compared with the frozen full output.
Two kinds of checks:
  IN-PROCESS (always bitwise required): fast vs frozen on full / 1 row / 1000 resampled / shuffled / repeat, the
    fast repeat call, the POSIX view load, the TabArena wrapper, and the pickle check. Both sides run in the same
    process on the same machine.
  REFERENCE (tolerance by default): frozen and fast vs ref_pred.npy / ref_1row.npy. The references were made on
    the authors' laptop (Windows, RTX 5070). On another machine (Linux, another GPU, another BLAS) cuBLAS and BLAS
    reductions round differently, so these rows can differ in the last bits. Tolerance:
        max |pred - ref| <= REF_RTOL * max(1, max |ref|),   REF_RTOL = 1e-8   (relative to the target scale).
    A row is reported "bitwise" or "within tol" (max abs, max elementwise rel, max abs / scale), or "FAIL".
    --strict-ref (or env AR_EQ_STRICT_REF=1) requires the reference rows to be bitwise too: use it for runs on
    the machine that made the references.
Exit code 0 only when every in-process check is bitwise and every reference row passes (bitwise or within tol).
Reads no label of X_pred (none is stored).
Freeze E (member E names): the freeze-0 fixtures (old member names) do not load. Make fixtures from freeze-E fits
with tools/make_eq_fixtures.py; their references come from the same machine (use --strict-ref there).
"""

from __future__ import annotations

import json
import os
import pickle
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REF_RTOL = 1e-8
STRICT_REF = os.environ.get("AR_EQ_STRICT_REF") == "1"


def same(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.shape != b.shape:
        return dict(bitwise=False, why=f"shape {a.shape} vs {b.shape}")
    eq = bool(a.tobytes() == b.tobytes())
    d = np.abs(a - b)
    return dict(bitwise=eq, max_abs=float(np.nanmax(d)) if d.size else 0.0)


def near_ref(a, ref, strict):
    """Reference row: bitwise, or max|a - ref| <= REF_RTOL * max(1, max|ref|) unless strict."""
    r = same(a, ref)
    if "max_abs" not in r:
        return dict(r, ok=False, status="FAIL")
    ref = np.asarray(ref, dtype=np.float64).ravel()
    a = np.asarray(a, dtype=np.float64).ravel()
    scale = max(1.0, float(np.nanmax(np.abs(ref)))) if ref.size else 1.0
    d = np.abs(a - ref)
    r.update(scale=scale, max_scaled=r["max_abs"] / scale, tol_abs=REF_RTOL * scale, rtol=REF_RTOL, strict=strict,
             max_rel=float(np.nanmax(d / np.maximum(np.abs(ref), 1e-300))) if d.size else 0.0,
             finite=bool(np.isfinite(a).all()))
    if r["bitwise"]:
        r.update(ok=True, status="bitwise")
    elif not strict and r["finite"] and r["max_abs"] <= REF_RTOL * scale:
        r.update(ok=True, status=f"within tol (max abs {r['max_abs']:.3g}, max rel {r['max_rel']:.3g})")
    else:
        r.update(ok=False, status=f"FAIL (max abs {r['max_abs']:.3g}, max rel {r['max_rel']:.3g})")
    return r


def sync():
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def timed(f, *a):
    sync()
    t = time.perf_counter()
    r = f(*a)
    sync()
    return r, time.perf_counter() - t


def main(fx_root, out, only=None, strict_ref=STRICT_REF):
    import torch

    import adaptive_regressor as H

    fx_root = Path(fx_root)
    env = dict(python=sys.version.split()[0], platform=platform.platform(), adaptive_regressor=H.__version__,
               har_file=H.__file__, torch=torch.__version__, cuda=torch.version.cuda,
               device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
               numpy=np.__version__, pandas=pd.__version__, files_checked=H.check_install(),
               cubin_cache=H.cubin_cache_dir())
    try:
        from tabarena.systems.adaptive_regression.system import AdaptiveRegressionSystemModel
    except ImportError:
        AdaptiveRegressionSystemModel = None
    res = dict(env=env, fixtures={}, ref_rtol=REF_RTOL, strict_ref=bool(strict_ref))
    all_ok = True
    for d in sorted(p for p in fx_root.iterdir() if (p / "fixture.json").exists()):
        name = d.name
        if only and name != only:
            continue
        work = str(d / "work")
        fin_names = json.loads((d / "work" / "final.json").read_text()).get("names") or []
        if any(not str(x).split(":", 1)[-1].startswith("E") for x in fin_names):
            # freeze 0 fixture (member names before the E rename): freeze E does not load it
            raise SystemExit(f"{name}: work dir has pre-E member names {fin_names}; make new fixtures with "
                             "tools/make_eq_fixtures.py")
        X = pd.read_parquet(d / "X_pred.parquet")
        X.columns = [str(c) for c in X.columns]
        n = len(X)
        rs = np.random.default_rng(0).integers(0, n, size=1000)
        perm = np.random.default_rng(1).permutation(n)
        batches = {"full": X, "row1": X.iloc[:1], "resample1000": X.iloc[rs].reset_index(drop=True),
                   "shuffled": X.iloc[perm].reset_index(drop=True)}
        r = {}
        # Frozen first, all batches, before the fast predictor exists: the fast predictor installs its cubin
        # loader into the halgpu modules, so a frozen run after it would not be the untouched frozen path.
        out_fz, out_fa = {}, {}
        fz, r["init_frozen_s"] = timed(H.load_predictor, work, "frozen")
        out_fz["full"], r["frozen_cold_s"] = timed(fz.predict, X)
        for k in ("row1", "resample1000", "shuffled"):
            out_fz[k] = fz.predict(batches[k])
        out_fz["repeat"], r["frozen_warm_s"] = timed(fz.predict, X)
        fa, r["init_fast_s"] = timed(H.load_predictor, work, "fast")
        r["fast_module"] = sys.modules["fastpred"].__file__
        out_fa["full"], r["fast_first_s"] = timed(fa.predict, X)
        for k in ("row1", "resample1000", "shuffled"):
            out_fa[k] = fa.predict(batches[k])
        out_fa["repeat"], r["fast_warm_s"] = timed(fa.predict, X)
        # Portability: load through the POSIX view (what Linux does with a Windows-fitted final.json) and compare.
        view, made = H.portable_work_dir(work, sep="/")
        r["posix_view_made"] = made is not None
        try:
            fv = H._load(view, "fast", None)
            out_view = fv.predict(X)
            del fv
        finally:
            if made:
                import shutil

                shutil.rmtree(made, ignore_errors=True)
        cmp = {k: same(out_fa[k], out_fz[k]) for k in out_fz}
        cmp["posix_view_fast_vs_frozen"] = same(out_view, out_fz["full"])
        refc = {"frozen_vs_ref_pred": near_ref(out_fz["full"], np.load(d / "ref_pred.npy"), strict_ref),
                "frozen_row1_vs_ref_1row": near_ref(out_fz["row1"], np.load(d / "ref_1row.npy"), strict_ref),
                "fast_vs_ref_pred": near_ref(out_fa["full"], np.load(d / "ref_pred.npy"), strict_ref),
                "fast_row1_vs_ref_1row": near_ref(out_fa["row1"], np.load(d / "ref_1row.npy"), strict_ref)}
        cmp["fast_repeat_vs_fast_first"] = same(out_fa["repeat"], out_fa["full"])
        if AdaptiveRegressionSystemModel is not None:
            fx = json.loads((d / "fixture.json").read_text())
            m = AdaptiveRegressionSystemModel(problem_type="regression", eval_metric=None,
                               tier="fast" if fx["entry"].endswith("_Fast") else "standard",
                               rules=fx["entry"].endswith("_StandardR"), predictor="fast")
            m._work, m._own_work = work, False
            m.pre_predict()
            live = m._predictor is not None
            pw = m._predict(X.copy())
            cmp["wrapper_fast_vs_frozen"] = same(pw.to_numpy(), out_fz["full"])
            blob = pickle.dumps(m)
            m2 = pickle.loads(blob)
            r["pickle_while_live"] = dict(predictor_live_before=live, predictor_in_pickle=m2._predictor is not None,
                                          pickle_bytes=len(blob), live_predictor_kept=m._predictor is not None)
            cmp["pickle_ok"] = dict(bitwise=bool(live and m2._predictor is None and m._predictor is not None))
            m._predictor = None
            del m, m2
        r["checks"] = cmp                      # in-process: bitwise required
        r["ref_checks"] = refc                 # vs the laptop references: bitwise or within tol (strict: bitwise)
        r["in_process_bitwise"] = all(v["bitwise"] for v in cmp.values())
        r["refs_ok"] = all(v["ok"] for v in refc.values())
        r["refs_all_bitwise"] = all(v["bitwise"] for v in refc.values())
        r["pass"] = r["in_process_bitwise"] and r["refs_ok"]
        all_ok &= r["pass"]
        r["n_pred"] = n
        res["fixtures"][name] = r
        print(name, "PASS" if r["pass"] else "FAIL", {k: v["bitwise"] for k, v in cmp.items()},
              {k: v["status"] for k, v in refc.items()},
              f"init frozen/fast {r['init_frozen_s']:.2f}/{r['init_fast_s']:.2f} s first {r['frozen_cold_s']:.3f}/"
              f"{r['fast_first_s']:.3f} warm {r['frozen_warm_s']:.3f}/{r['fast_warm_s']:.3f}", flush=True)
        del fz, fa
        torch.cuda.empty_cache()
    res["all_pass"] = bool(all_ok)
    Path(out).write_text(json.dumps(res, indent=1, default=str))
    print("ALL PASS" if all_ok else "SOME FAILED")
    return 0 if all_ok else 1


def driver(fx_root, out, strict_ref=STRICT_REF):
    """One fresh process per fixture: the fast predictor patches the halgpu kernel loader in its process, so the
    frozen predictor of the next fixture must not share that process."""
    import subprocess

    names = sorted(p.name for p in Path(fx_root).iterdir() if (p / "fixture.json").exists())
    parts, ok = {}, True
    for nm in names:
        part = Path(out).with_suffix(f".{nm}.json")
        rc = subprocess.call([sys.executable, "-P", __file__, fx_root, str(part), nm]
                             + (["--strict-ref"] if strict_ref else []))
        r = json.loads(part.read_text()) if part.exists() else {"fixtures": {}, "all_pass": False}
        parts[nm] = r["fixtures"].get(nm, {"pass": False, "error": f"exit {rc}"})
        env = r.get("env")
        ok &= rc == 0 and r.get("all_pass", False)
    res = dict(env=env, fixtures=parts, all_pass=bool(ok), n=len(names), ref_rtol=REF_RTOL, strict_ref=bool(strict_ref),
               in_process_all_bitwise=all(f.get("in_process_bitwise", False) for f in parts.values()),
               refs_all_bitwise=all(f.get("refs_all_bitwise", False) for f in parts.values()))
    Path(out).write_text(json.dumps(res, indent=1, default=str))
    print("ALL PASS" if ok else "SOME FAILED", len(names), "fixtures", "| in-process all bitwise:",
          res["in_process_all_bitwise"], "| references all bitwise:", res["refs_all_bitwise"],
          "| references: strict (bitwise required)" if strict_ref else f"| reference tol: {REF_RTOL:g} x max(1, max|ref|)", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    strict = STRICT_REF or "--strict-ref" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--strict-ref"]
    if len(args) > 2:
        sys.exit(main(args[0], args[1], args[2], strict_ref=strict))
    sys.exit(driver(args[0], args[1], strict_ref=strict))

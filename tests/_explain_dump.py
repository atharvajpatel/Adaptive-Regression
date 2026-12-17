"""Helper for test_explain.py: run one explainer implementation and save its outputs (one process per run).

Usage: python _explain_dump.py <research|package> <work_dir> <X.parquet> <n_rows> <out.npz> [research_dir]

The research code and the package load the same top-level engine modules (halmodel, harfinal, ...), so each
implementation runs in its own process. CUDA is hidden by the caller (CUDA_VISIBLE_DEVICES=-1).
"""

import json
import sys

import numpy as np
import pandas as pd


def build(impl, work, research_dir):
    if impl == "research":
        sys.path.insert(0, research_dir)
        import har_explain as H  # research module (not shipped)
        import har_feature as HF

        ex = H.HARExplainer(work)
        return ex, HF.FeatureAPI(ex)
    from adaptive_regressor import explain

    e = explain.load(work)
    return e.core, e.features


def grid_of(FA, a):
    v = FA.Xref[a]
    if not FA.is_num(a):
        return [*sorted(map(str, v.astype(str).unique())), "__unseen_level__"]
    v = v.to_numpy(float)
    v = v[np.isfinite(v)]
    lo, hi = float(v.min()), float(v.max())
    r = hi - lo if hi > lo else 1.0
    return sorted(
        set(np.linspace(lo - 0.05 * r, hi + 0.05 * r, 41).tolist() + np.quantile(v, np.linspace(0, 1, 21)).tolist())
    )


def main():
    impl, work, xp, n, out = sys.argv[1:6]
    research_dir = sys.argv[6] if len(sys.argv) > 6 else ""
    ex, FA = build(impl, work, research_dir)
    X = pd.read_parquet(xp).iloc[: int(n)].reset_index(drop=True)
    x = X.iloc[[0]].reset_index(drop=True)
    V = list(FA.V)
    res, js = {}, {}
    r = ex.explain(X)
    for k in ("pred", "score", "recon", "delta_clip"):
        res[k] = r[k]
    for i, p in enumerate(r["parts"]):
        res[f"part{i}/intercept"] = p["intercept"]
        res[f"part{i}/mains"] = p["mains"]
        res[f"part{i}/rest"] = p["rest"]
        for (a, b), v in sorted(p["pairs"].items()):
            res[f"part{i}/pair{a}_{b}"] = v
        if p.get("allsub") is not None:
            res[f"part{i}/allsub"] = p["allsub"]
        res[f"part{i}/f"] = np.asarray(p["f"], float)
    S2 = tuple(V[:2])
    for kind in ("purified", "raw"):
        for S in ((), (V[0],), S2):
            res[f"subset/{kind}/{'|'.join(S)}"] = FA.explain_subset(X, S, kind=kind)["total"]
    for a in V:
        ef = FA.explain_feature(X, a)
        res[f"feat/{a}/C"] = ef["purified"]
        res[f"feat/{a}/R"] = ef["raw"]
        for (key, gname), d in ef["by_part"].items():
            res[f"feat/{a}/{key}/{gname}/C"] = d["purified"]
            res[f"feat/{a}/{key}/{gname}/R"] = d["raw"]
        js[f"rules/{a}"] = FA.rules_containing(a)
        js[f"complexity/{a}"] = FA.feature_complexity(a, x)
        ff = FA.feature_function(a, x, grid_of(FA, a))
        res[f"ff/{a}/pred"] = ff["pred"]
        res[f"ff/{a}/score"] = ff["score"]
        for k, v in ff["member_values"].items():
            res[f"ff/{a}/m/{k}"] = v
        js[f"ff_regions/{a}"] = {k: [str(z) for z in v] for k, v in ff["regions"].items()}
        bp = FA.feature_breakpoints(a, x, with_clip=False)
        js[f"bp/{a}"] = bp
        if FA.is_num(a):
            lo, hi = float(FA.Xref[a].min()), float(FA.Xref[a].max())
            js[f"delta/{a}"] = FA.delta(a, hi, lo, x)
    np.savez(out, **{k: np.asarray(v) for k, v in res.items()})
    with open(out[:-4] + ".json", "w") as f:
        json.dump(js, f, sort_keys=True, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(impl, "keys", len(res), "json", len(js), flush=True)


if __name__ == "__main__":
    main()

r"""R35 common part: paths, the d3 dev splits, the label-free export, the input map, code hashes.

PREREG: runs/logs/r35/PREREG.md (binding). Regression only. Dev data only (Lite r0_f0 TRAINING rows).
No existing file is edited. This file reads the frozen code and calls it.

d3 splits. halmodel.devsplits25.make_dev_splits with n_repeats = 4. Each repeat r uses its own seeds
(outer seed + r, inner seed + 1000 (r + 1) + f), so repeats 0-2 do not change. The check below proves it:
the repeat 0-2 hashes must equal the sealed hashes in runs/logs/r25/F/split_hashes.json. The d3 hashes go to a
NEW file (runs/logs/r35/split_hashes_d3.json). The sealed file is not written.
The loader is a copy of runs/r26_common.load_data (source "dev:dR_F") with n_repeats = 4.

Subcommands:
  splits   make the d3 splits, check repeats 0-2 against the seal, write the d3 hashes (no fit).
  export   inputs/<task>_<split>.pkl (no dev-test label), devlabels/<task>_<split>.npy, inputs/meta.json
           (the r30G_validate format), units/<task>_<split>.npz (input map U, Ut) + units/<task>_<split>_map.pkl.
  manifest write runs/logs/r35/code_manifest.json (sha256 of every code file of the R35 path).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (ROOT, HERE, os.path.join(ROOT, "integration", "tabarena_har_final")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

OUT = os.path.join(HERE, "logs", "r35")
INPUTS = os.path.join(OUT, "inputs")
DEVLAB = os.path.join(OUT, "devlabels")
UNITS = os.path.join(OUT, "units")
HAR = os.path.join(OUT, "har")                 # R30G_OUT of the HAR Standard runs
RULES = os.path.join(OUT, "rules")
EXPORT = os.path.join(OUT, "export")
REFS = os.path.join(OUT, "refs")
SEALED = os.path.join(HERE, "logs", "r25", "F", "split_hashes.json")
D3_HASHES = os.path.join(OUT, "split_hashes_d3.json")
MANIFEST = os.path.join(OUT, "code_manifest.json")
STOPF = os.path.join(OUT, "STOP")
N_REPEATS = 4
HARD = ("houses", "superconductivity", "physiochemical_protein", "diamonds")
CONTROL = ("miami_housing", "wine_quality")
TASKS = HARD + CONTROL
SPLITS = ("d3_0", "d3_1", "d3_2")
TIE = 1e-6                                     # relative tie tolerance of every selection (PREREG section 4)

# Code files of the R35 path. Their sha256 goes into every call json; the queue refuses to start a job when a
# file differs from the manifest (no mixed code versions in one queue; audit R3).
CODE_FILES = [
    "runs/r35_common.py", "runs/r35_har.py", "runs/r35_har32.py", "runs/r35_check.py", "runs/r35_score.py", "runs/r35_cact.py", "runs/r35_rules.py", "runs/r35_queue.py",
    "runs/r35_refs.py", "runs/r35_en7.py", "runs/r35_rules7.py", "runs/r35_val7.py",   # Amendment 7
    "runs/r34d_solvers_fast.py", "runs/r34d_rules_gpu.py", "runs/r34d_speed_bench.py", "runs/r34d_gpu_ab.py",
    "runs/r34d_members_fast.py", "runs/r34b_solvers.py", "runs/r34b_run.py", "runs/r34_run.py", "runs/r34c_run.py",
    "runs/r33AB_rules.py", "runs/r32A_arms.py", "runs/r30G_validate.py", "runs/r32D_runner.py", "halmodel/anytime32.py", "runs/r28_actions.py", "halmodel/solve28.py", "runs/r28_runner.py", "runs/r27_anytime.py",
    "runs/r26_common.py", "halmodel/anytime26.py", "halmodel/anytime28.py", "halmodel/har_nys_port.py",
    "halmodel/devsplits25.py", "halmodel/preprocess.py", "halmodel/har2.py",
    "integration/tabarena_har_final/harfinal/members.py",
]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sha_arr(a):
    """The r30G_validate.sha_arr rule (int64 bytes for ints, float64 bytes otherwise)."""
    a = np.asarray(a)
    a = a.astype(np.int64) if a.dtype.kind in "iub" else a.astype(np.float64)
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def code_shas():
    out = {}
    for f in CODE_FILES:
        p = os.path.join(ROOT, f)
        out[f] = sha_file(p) if os.path.exists(p) else None
    return out


def code_check():
    """(ok, diff). ok = every code file equals the manifest."""
    if not os.path.exists(MANIFEST):
        return False, ["no manifest"]
    ref = json.load(open(MANIFEST))["files"]
    now = code_shas()
    diff = [f for f in CODE_FILES if ref.get(f) != now.get(f)]
    return not diff, diff


def atomic_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + f".tmp{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, default=_jdef)
    os.replace(tmp, path)


def _jdef(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


# ================================================================================================= d3 splits
def dev_splits(task):
    """The r26_common.load_data split code with n_repeats = 4. Returns (outer, Xtr, ytr, splits, ginfo).
    Reads the dataset labels of the outer TRAINING rows only (the Lite test rows stay sealed)."""
    import r26_common as C26
    from halmodel import devsplits25 as DS
    meta, df, tr, te, clean_columns = C26._read(task)
    Xall = clean_columns(df.drop(columns="__target__"))
    yall = df["__target__"].to_numpy(float)
    outer = DS.load_lite_outer(task)
    Xtr = Xall.iloc[outer.train].reset_index(drop=True)
    ytr = yall[outer.train]
    del df, yall
    groups, ginfo = DS.resolve_groups(DS.x_keys(Xtr), "auto")
    splits = DS.make_dev_splits(outer.train, ytr, "regression", groups=groups, n_repeats=N_REPEATS, n_folds=3,
                                inner_folds=5, forbidden=outer.test)
    chk = DS.check_dev_splits(splits, outer, None if groups is None else dict(zip(outer.train.tolist(),
                                                                                 groups.tolist())))
    assert chk["n_repeats"] == N_REPEATS
    return outer, Xtr, ytr, splits, dict(ginfo, check=chk)


def split_hashes(task, outer, ytr, splits):
    from halmodel import devsplits25 as DS
    y_by_row = np.zeros(outer.n_rows, dtype=float)
    y_by_row[outer.train] = ytr
    return DS.split_hashes(splits, y_by_row, outer, task)


def cmd_splits(a):
    """Make d3; check repeats 0-2 against the seal; record the d3 hashes. Stops (exit 2) on any mismatch."""
    sealed = json.load(open(SEALED))
    keys = ("idx_train", "idx_test", "foldid", "y", "yt")
    rep = {}
    d3 = json.load(open(D3_HASHES)) if os.path.exists(D3_HASHES) else {}
    bad = []
    for t in a.tasks:
        t0 = time.time()
        outer, Xtr, ytr, splits, ginfo = dev_splits(t)
        hs = split_hashes(t, outer, ytr, splits)
        same = {}
        for k, h in hs.items():
            r = k.rsplit("_d", 1)[1][0]
            if r in "012":
                ok = k in sealed and all(sealed[k][kk] == h[kk] for kk in keys)
                same[k] = ok
                if not ok:
                    bad.append(k)
            else:
                if k in d3:
                    assert all(d3[k][kk] == h[kk] for kk in keys), f"{k}: d3 hash changed"
                d3[k] = h
        # the production loader (r26) and this loader give the same d2 data (y and fold ids of the r30G export)
        prod = {}
        for root in (os.path.join(HERE, "logs", "r30", "G", "inputs"), os.path.join(HERE, "logs", "r33", "B", "frozen", "inputs")):
            mp = os.path.join(root, "meta.json")
            if os.path.exists(mp):
                m = json.load(open(mp))
                for s in splits:
                    k2 = f"{t}_{s.name}"
                    if k2 in m and k2 not in prod:
                        pos = {int(r): i for i, r in enumerate(outer.train)}
                        itr = np.array([pos[int(r)] for r in s.train])
                        prod[k2] = (sha_arr(ytr[itr]) == m[k2]["y"]) and (sha_arr(s.inner_fold) == m[k2]["foldid"])
        rep[t] = dict(repeats_0_2_equal_sealed=all(same.values()), n_checked=len(same), grouped=ginfo["grouped"],
                      copy_share=ginfo["copy_share"], prod_loader_equal=prod, sec=round(time.time() - t0, 2),
                      d3={k: dict(n=h["n"], nt=h["nt"], idx_test=h["idx_test"][:16], foldid=h["foldid"][:16])
                          for k, h in hs.items() if "_d3_" in k})
        log(t, "repeats 0-2 equal the seal:", all(same.values()), "prod loader:", prod)
    if bad:
        atomic_json(os.path.join(OUT, "splits_check.json"), dict(ok=False, bad=bad, tasks=rep))
        log("STOP: sealed hash mismatch", bad)
        sys.exit(2)
    for k, h in d3.items():                        # record time stamp of the first record
        h.setdefault("recorded", time.strftime("%Y-%m-%d %H:%M:%S"))
    atomic_json(D3_HASHES, d3)
    atomic_json(os.path.join(OUT, "splits_check.json"), dict(ok=True, tasks=rep, d3_file=D3_HASHES,
                                                             d3_file_sha256=sha_file(D3_HASHES)))
    log("d3 hashes written:", D3_HASHES, len(d3), "entries")


# ================================================================================================= input map
class InputMap:
    """The production E7 input map (r32A_arms.input_map): Preprocessor (high_card frequency, zero labels) +
    FeatureTransform rank / min-max + clip to [0, 1]. Fitted on the dev-train X only (label-free).
    names[j] = the Preprocessor feature name of column j of U (the name map of the F_S export)."""

    def fit(self, X):
        from halmodel.preprocess import Preprocessor
        from halmodel.har2 import FeatureTransform
        self.prep = Preprocessor(high_card="frequency", seed=0)
        Z = self.prep.fit_transform(X.reset_index(drop=True), np.zeros(len(X)))
        self.tf = FeatureTransform().fit(Z)
        self.kinds = ["rank" if "rank" in self.tf.options(j) else "minmax" for j in range(Z.shape[1])]
        self.names = [str(v) for v in self.prep.names_]
        self.columns_in = [str(c) for c in X.columns]
        self._U = np.ascontiguousarray(np.clip(self.tf.apply(Z, self.kinds), 0.0, 1.0))
        return self

    def apply(self, X):
        Z = self.prep.transform(X.reset_index(drop=True))
        return np.ascontiguousarray(np.clip(self.tf.apply(Z, self.kinds), 0.0, 1.0))


# ================================================================================================= export
def load_dev(task, split, cache=None):
    """r26_common.load_data(task, 'dev:<split>') with n_repeats = 4. Returns (data dict, dev-test labels)."""
    outer, Xtr, ytr, splits, ginfo = cache or dev_splits(task)
    from halmodel import devsplits25 as DS
    sp = next(s for s in splits if s.name == split)
    pos = {int(r): i for i, r in enumerate(outer.train)}
    itr = np.array([pos[int(r)] for r in sp.train])
    ite = np.array([pos[int(r)] for r in sp.test])
    X, y = Xtr.iloc[itr].reset_index(drop=True), ytr[itr]
    Xt = Xtr.iloc[ite].reset_index(drop=True)
    info = dict(source=f"dev:{split}", grouped=bool(sp.grouped), copy_share=ginfo.get("copy_share"),
                n_test=len(ite), dev_test_rows_sha=DS.sha256_ids(sp.test))
    d = dict(task=task, X=X, y=np.asarray(y, float), Xt=Xt, foldid=np.asarray(sp.inner_fold), info=info,
             cat_cols=[c for c in X.columns if str(X[c].dtype) in ("category", "object", "bool")])
    assert not np.intersect1d(sp.train, sp.test).size, "dev train / test overlap"
    return d, np.asarray(ytr[ite], float)


def cmd_export(a):
    os.makedirs(INPUTS, exist_ok=True)
    os.makedirs(DEVLAB, exist_ok=True)
    os.makedirs(UNITS, exist_ok=True)
    mp = os.path.join(INPUTS, "meta.json")
    meta = json.load(open(mp)) if os.path.exists(mp) else {}
    for t in a.tasks:
        cache = None
        for sp in a.splits:
            k = f"{t}_{sp}"
            upath = os.path.join(UNITS, f"{k}.npz")
            if k in meta and os.path.exists(upath):
                continue
            cache = cache or dev_splits(t)
            d, yt = load_dev(t, sp, cache)
            for bad in ("yt", "y_test", "y_dev_test"):
                assert bad not in d, f"leakage: {bad}"
            assert len(yt) == len(d["Xt"])
            np.save(os.path.join(DEVLAB, f"{k}.npy"), yt)
            with open(os.path.join(INPUTS, k + ".pkl"), "wb") as f:
                pickle.dump(d, f, protocol=4)
            meta[k] = dict(n=len(d["y"]), n_test=len(d["Xt"]), y=sha_arr(d["y"]), foldid=sha_arr(d["foldid"]),
                           yt=sha_arr(yt), dev_test_rows_sha=d["info"].get("dev_test_rows_sha"))
            atomic_json(mp, meta)
            # rule-member unit: input map fitted on the dev-train X only
            t0 = time.time()
            import r35_common as _self                # pickle the class as r35_common.InputMap, not __main__
            im = _self.InputMap().fit(d["X"])
            U, Ut = im._U, im.apply(d["Xt"])
            del im._U
            import r32A_arms as RA                  # frozen production input map: must be equal (bitwise)
            U2, Ut2 = RA.input_map(d["X"], d["Xt"])
            assert np.array_equal(U, U2) and np.array_equal(Ut, Ut2), f"{k}: input map differs from r32A_arms"
            assert np.array_equal(im.apply(d["X"]), U), f"{k}: input map not reproducible on dev-train X"
            mpath = os.path.join(UNITS, f"{k}_map.pkl")
            with open(mpath, "wb") as f:
                pickle.dump(im, f, protocol=4)
            np.savez(upath, U=U, Ut=Ut, y=d["y"], fid=d["foldid"], y_sha=sha_arr(d["y"]), fid_sha=sha_arr(d["foldid"]),
                     names=np.asarray(im.names, object), map_sha=sha_file(mpath))
            log("exported", k, "n", len(d["y"]), "n_test", len(yt), "U", U.shape, f"map {time.time() - t0:.1f}s")


def load_unit(task, split):
    """Label-free rule-member unit (U, Ut, dev-train y, fold ids, names, map path)."""
    p = os.path.join(UNITS, f"{task}_{split}.npz")
    u = np.load(p, allow_pickle=True)
    assert str(u["y_sha"]) == sha_arr(u["y"]) and str(u["fid_sha"]) == sha_arr(u["fid"]), "unit sha mismatch"
    return dict(X=np.asarray(u["U"], float), Xt=np.asarray(u["Ut"], float), y=np.asarray(u["y"], float),
                fid=np.asarray(u["fid"]), feats=[str(v) for v in u["names"]], y_sha=str(u["y_sha"]),
                map_path=os.path.join(UNITS, f"{task}_{split}_map.pkl"), map_sha=str(u["map_sha"]))


def load_dev_labels(task, split):
    """Dev-test labels. Only the scoring step calls this (never a fit or a selection)."""
    return np.load(os.path.join(DEVLAB, f"{task}_{split}.npy"))


def cmd_manifest(a):
    atomic_json(MANIFEST, dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), files=code_shas()))
    log("manifest written", MANIFEST)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("splits")
    s.add_argument("--tasks", nargs="+", default=list(TASKS))
    s = sub.add_parser("export")
    s.add_argument("--tasks", nargs="+", default=list(TASKS))
    s.add_argument("--splits", nargs="+", default=list(SPLITS))
    sub.add_parser("manifest")
    a = ap.parse_args()
    {"splits": cmd_splits, "export": cmd_export, "manifest": cmd_manifest}[a.cmd](a)


if __name__ == "__main__":
    main()

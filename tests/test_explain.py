"""adaptive_regressor.explain: equivalence with the verified research code, reconstruction, overlap flag.

CPU only (CUDA hidden in the child processes). No fit. The tests need a fitted work dir (a fixture) and, for the
equivalence test, the research code. Paths come from env vars; a missing path skips the test:
  HAR_EXPLAIN_FIXTURE   fixture folder with work/ and X_dev.parquet.
                        Freeze E: the fixture work dir must be a freeze-E fit (member E names); others skip.
  HAR_EXPLAIN_RESEARCH  folder with har_explain.py and har_feature.py (the research code)
  HAR_EXPLAIN_HEAVY     extra fixture folders for the equivalence test, separated by ";" (for example diamonds)
  HAR_EXPLAIN_GA2M      folder with <task>_HAR_StandardR/{work, X_dev.parquet} fixtures that hold E2 / E3
                        members (the GA2M exporter tests; one test set per fixture; freeze-E fits only)
"""

import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

_NONE = Path("__no_fixture__")  # no default: without the env vars the fixture tests skip
FIXTURE = Path(
    os.environ.get("HAR_EXPLAIN_FIXTURE", _NONE / "fixture")
)
RESEARCH = Path(os.environ.get("HAR_EXPLAIN_RESEARCH", _NONE / "research"))
HEAVY = [Path(p) for p in os.environ.get("HAR_EXPLAIN_HEAVY", "").split(";") if p]
DUMP = Path(__file__).with_name("_explain_dump.py")
N_ROWS = 20
TOL = 1e-12


def _e_names(fixture):
    """True when the fixture work dir was fitted by freeze E (member E names); freeze E cannot load older fits."""
    f = fixture / "work" / "final.json"
    if not f.is_file():
        return False
    names = json.loads(f.read_text()).get("names") or []
    return all(str(n).split(":", 1)[-1].startswith("E") for n in names)


needs_fixture = pytest.mark.skipif(not _e_names(FIXTURE), reason="no fitted freeze-E fixture (member E names)")
# The research code (har_explain.py) reads the member names before the E rename, and freeze E cannot load a
# pre-E work dir. So the package-vs-research test cannot run on freeze E. Set HAR_EXPLAIN_RESEARCH_E=1 only with
# research code that reads E names. Freeze E was checked against the freeze-0 package instead (old-vs-new explain
# on the same fit, member keys mapped).
RESEARCH_E = os.environ.get("HAR_EXPLAIN_RESEARCH_E") == "1"


def _env():
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _dump(impl, fixture, out):
    cmd = [
        sys.executable,
        str(DUMP),
        impl,
        str(fixture / "work"),
        str(fixture / "X_dev.parquet"),
        str(N_ROWS),
        str(out),
        str(RESEARCH),
    ]
    r = subprocess.run(cmd, env=_env(), capture_output=True, text=True, timeout=3600, check=False)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-4000:]
    return dict(np.load(out, allow_pickle=False)), json.loads(Path(str(out)[:-4] + ".json").read_text())


def _compare(fixture, tmp_path):
    a, ja = _dump("research", fixture, tmp_path / "research.npz")
    b, jb = _dump("package", fixture, tmp_path / "package.npz")
    assert set(a) == set(b)
    worst, n_bitwise = 0.0, 0
    for k in a:
        x, y = a[k], b[k]
        assert x.shape == y.shape, k
        if x.dtype.kind in "fc":
            if np.array_equal(x, y, equal_nan=True):
                n_bitwise += 1
                continue
            d = float(np.nanmax(np.abs(x - y)) / max(1.0, float(np.nanmax(np.abs(x)))))
            worst = max(worst, d)
            assert d <= TOL, (k, d)
        else:
            assert np.array_equal(x, y), k
    assert ja == jb
    return {"arrays": len(a), "bitwise": n_bitwise, "worst_scaled": worst, "json_items": len(ja)}


@needs_fixture
@pytest.mark.skipif(not (RESEARCH / "har_explain.py").is_file() or not RESEARCH_E, reason="no E-name research code")
def test_package_equals_research(tmp_path):
    rep = _compare(FIXTURE, tmp_path)
    print("equivalence", FIXTURE.name, rep)


@pytest.mark.skipif(
    not HEAVY or not (RESEARCH / "har_explain.py").is_file() or not RESEARCH_E, reason="HAR_EXPLAIN_HEAVY not set"
)
def test_package_equals_research_heavy(tmp_path):
    for i, fx in enumerate(HEAVY):
        d = tmp_path / str(i)
        d.mkdir()
        rep = _compare(fx, d)
        print("equivalence", fx.name, rep)


# ---------------------------------------------------------------------------------------------- in-process tests
@pytest.fixture(scope="module")
def loaded():
    if not (FIXTURE / "work" / "final.json").is_file():
        pytest.skip("no fitted fixture")
    import pandas as pd

    from adaptive_regressor import explain

    ex = explain.load(FIXTURE / "work")
    X = pd.read_parquet(FIXTURE / "X_dev.parquet").iloc[:N_ROWS].reset_index(drop=True)
    return ex, X


def _scale(v):
    return max(1.0, float(np.max(np.abs(v))))


def test_reconstruction(loaded):
    """View 2 (and the stack parts): b0 + sum of the parts + Delta_clip = prediction; all 2^D subsets = member value."""
    ex, X = loaded
    r = ex.explain(X)
    ev = ex.evaluate(X)
    s = _scale(r["pred"])
    assert np.max(np.abs(r["recon"] - r["pred"])) <= 1e-9 * s
    assert np.max(np.abs(r["pred"] - ev["pred"])) <= 1e-9 * s
    for p in r["parts"]:
        if p.get("allsub") is not None and len(p["allsub_rows"]):
            assert np.max(np.abs(p["allsub"].sum(1) - p["weight"] * p["f"])) <= 1e-9 * s


@pytest.mark.parametrize("kind", ["purified", "raw"])
def test_all_named_subsets_sum_to_score(loaded, kind):
    """Views 1 and 2: the sum of F_S over all subsets S (S = () included) is score - b0 (each S counted once)."""
    ex, X = loaded
    V = ex.feature_names
    if len(V) > 8:
        pytest.skip("too many subsets for this check")
    tot = np.zeros(len(X))
    for q in range(len(V) + 1):
        for S in itertools.combinations(V, q):
            tot += ex.explain_subset(X, S, kind=kind)["total"]
    ev = ex.evaluate(X)
    assert np.max(np.abs(tot - (ev["score"] - ev["b0"]))) <= 1e-9 * _scale(ev["score"])


def test_aggregates_are_flagged_non_additive(loaded):
    """View 3: C_a / R_a carry additive=False; their sum over features is not the score; C_a meets its identity."""
    from adaptive_regressor import explain

    ex, X = loaded
    V = ex.feature_names
    agg = [ex.explain_feature(X, a, with_rules=False) for a in V]
    assert all(e["additive"] is False and e["note"] == explain.AGGREGATE_NOTE for e in agg)
    r = ex.explain(X)
    centred = r["score"] - r["b0"] - sum(p["intercept"] for p in r["parts"])  # sum of all non-empty F_S
    sum_c = sum(e["purified"] for e in agg)
    # the model has interactions: summing the overlapping aggregates double counts them
    assert np.max(np.abs(sum_c - centred)) > 1e-6 * _scale(r["score"])
    # identity (no gate in this fixture): s(x) - C_a(x) = E_{x'_a ~ mu_a} s(x'_a, x_-a), mu_a = training marginal
    gated = any(p["gate"] != "global" for p in r["parts"])
    if gated:
        pytest.skip("gated members: the identity holds only where no gate changes with a")
    Xref = ex.core.Xref
    x = X.iloc[[0]].reset_index(drop=True)
    for a, e in zip(V, agg):
        ff = ex.feature_function(a, x, list(Xref[a]))
        lhs = r["score"][0] - e["purified"][0]
        assert abs(lhs - ff["score"].mean()) <= 1e-9 * _scale(r["score"]), a


# ---------------------------------------------------------------------------------------------- GA2M members (E2, E3)
GA2M_ROOT = Path(os.environ.get("HAR_EXPLAIN_GA2M", _NONE / "explain_ga2m" / "fixtures"))
GA2M_FIX = sorted(p for p in GA2M_ROOT.glob("*_HAR_StandardR") if _e_names(p))
GA2M_TOL_STACK = 1e-10  # relative to max |prediction|
GA2M_TOL_MEMBER = 1e-12  # relative to max |member value|


def _rel(a, b):
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b)))) / max(1e-300, float(np.max(np.abs(b))))


def _ga2m_members(work, Xref):
    """Every E2 / E3 member file of a work dir (also zero-weight ones) -> (aid, member object, GA2MTerm)."""
    import pickle

    from adaptive_regressor.explain import _core, _ga2m

    fin = json.loads((work / "final.json").read_text())
    root = work / fin["har_root"].replace("\\", "/")
    st = json.loads((root / "state.json").read_text())
    out = []
    for aid in ("E2", "E3"):
        rec = st["members"].get(aid)
        if not rec or not rec.get("file"):
            continue
        with _core._cpu_storages(), open(root / rec["file"], "rb") as fh:
            obj = pickle.load(fh)
        t = _ga2m.GA2MTerm.from_dmember(obj, Xref) if aid == "E2" else _ga2m.GA2MTerm.from_e3(obj, Xref)
        out.append((aid, obj, t))
    return out


@pytest.fixture(scope="module", params=GA2M_FIX, ids=[p.name for p in GA2M_FIX])
def ga2m_loaded(request):
    import pandas as pd

    from adaptive_regressor import explain

    ex = explain.load(request.param / "work")
    X = pd.read_parquet(request.param / "X_dev.parquet")
    return ex, X, request.param


@pytest.mark.skipif(not GA2M_FIX, reason="no E2 / E3 fixture (HAR_EXPLAIN_GA2M)")
def test_ga2m_stack_reconstruction(ga2m_loaded):
    """b0 + all parts + Delta_clip = prediction; each E2 / E3 part: all 2^D subsets = w * member value."""
    ex, X, _ = ga2m_loaded
    r = ex.explain(X)
    assert _rel(r["recon"], r["pred"]) <= GA2M_TOL_STACK
    for p in r["parts"]:
        if p["family"].startswith(("E2", "E3")):
            assert _rel(p["allsub"].sum(1), p["weight"] * p["f"]) <= GA2M_TOL_MEMBER
            assert _rel(ex.part_sum(p), p["weight"] * p["f"]) <= GA2M_TOL_MEMBER


@pytest.mark.skipif(not GA2M_FIX, reason="no E2 / E3 fixture (HAR_EXPLAIN_GA2M)")
def test_ga2m_member_exact(ga2m_loaded):
    """Member level: raw terms and purified terms each sum to the member's own predict (E2: DMember.predict;
    E3: the refit's decision_function with the engine on CPU). Also the zero-weight members of the work dir."""
    import copy

    import torch

    ex, X, fx = ga2m_loaded
    Xc = ex.features.clean(X)
    mem = _ga2m_members(fx / "work", ex.core.Xref)
    assert mem
    for aid, obj, t in mem:
        e = t.evaluate(Xc)
        if aid == "E2":
            own = np.asarray(obj.predict(Xc), float)
        else:
            o2 = copy.deepcopy(obj)
            o2.m.model_.device = torch.device("cpu")
            own = np.asarray(o2.predict(Xc), float)
        assert _rel(e["f"], own) <= GA2M_TOL_MEMBER, aid
        assert _rel(t.intercept_raw + sum(e["raw"].values()), own) <= GA2M_TOL_MEMBER, aid
        assert _rel(t.intercept + sum(e["purified"].values()), own) <= GA2M_TOL_MEMBER, aid
        # purified mains: mean 0 under mu (the training rows); pairs: mean 0 in each variable, the other fixed
        pr = t.purified(ex.core.Xref)
        sc = max(1.0, float(np.max(np.abs(own))))
        assert all(abs(float(v.mean())) <= 1e-12 * sc for S, v in pr.items() if len(S) == 1), aid
        for S in [S for S in pr if len(S) == 2][:2]:
            for o in S:
                a = t.var_names[o]
                F = ex.features.frame(Xc.iloc[[0]].reset_index(drop=True), a, list(ex.core.Xref[a]))
                v = t.purified(ex.features.clean(F)).get(S, np.zeros(len(F)))
                assert abs(float(v.mean())) <= 1e-12 * sc, (aid, S, a)


@pytest.mark.skipif(not GA2M_FIX, reason="no E2 / E3 fixture (HAR_EXPLAIN_GA2M)")
@pytest.mark.parametrize("kind", ["purified", "raw"])
def test_ga2m_all_named_subsets_sum_to_score(ga2m_loaded, kind):
    ex, X, _ = ga2m_loaded
    V = ex.feature_names
    X = X.iloc[:20]
    tot = np.zeros(len(X))
    for q in range(len(V) + 1):
        for S in itertools.combinations(V, q):
            tot += ex.explain_subset(X, S, kind=kind)["total"]
    ev = ex.evaluate(X)
    assert _rel(tot, ev["score"] - ev["b0"]) <= GA2M_TOL_STACK


@pytest.mark.skipif(not GA2M_FIX, reason="no E2 / E3 fixture (HAR_EXPLAIN_GA2M)")
def test_ga2m_feature_identity_and_export(ga2m_loaded):
    """View 3 identity s(x) - C_a(x) = E_{mu_a} s(x'_a, x_-a) (no region member in these fixtures), and the JSON
    export of one feature."""
    ex, X, _ = ga2m_loaded
    r = ex.explain(X.iloc[[0]])
    if any(p["gate"] != "global" for p in r["parts"]):
        pytest.skip("region members present")
    x = X.iloc[[0]].reset_index(drop=True)
    s = ex.evaluate(x)["score"][0]
    for a in ex.feature_names:
        e = ex.explain_feature(x, a, with_rules=False)
        ff = ex.feature_function(a, x, list(ex.core.Xref[a]))
        assert abs(s - e["purified"][0] - ff["score"].mean()) <= 1e-10 * max(1.0, abs(s)), a
    a0 = next(a for a in ex.feature_names if ex.features.is_num(a))
    json.dumps(ex.export_feature(a0, x, mode="coarse"), default=float)


def test_views_are_documented():
    from adaptive_regressor import explain

    assert set(explain.VIEWS) == {"raw", "purified", "aggregate", "response"}
    assert "never add" in explain.VIEWS["aggregate"]

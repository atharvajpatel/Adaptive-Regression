r"""Round 26 O5: anytime runtime for the REGRESSION-ONLY HAR runner (engine-agnostic core).

This module holds no member code. It gives:
  - WallClock / FakeClock: the budget clock. The real clock counts WALL time from the PROCESS START (psutil create
    time). So the data load, the child spawn, the stack refits and the serialization are all on the clock.
  - Regime: FAST (max 300 s), STANDARD (hard 3600 s), FULL (max 14400 s). Each has a 60 s finalisation reserve.
  - CostModel26: validated cost estimates. A missing / NaN / inf / non-positive estimate gets an EXPLICIT
    conservative fallback (recorded with the reason). The fallback never disables the scheduler.
  - Stack26: the regression convex stack. The SAME column transform is used to fit and to apply the weights.
    The output transform (clip to the training y range) is part of the documented model equation.
  - CheckpointStore: atomic checkpoint after every finished action; freeze (sha256 manifest, read-only files);
    resume into a NEW directory, so the frozen artifact never changes.
  - ChildExecutor / InlineExecutor: one action at a time. The child executor kills the whole process tree at the
    action cap and checks that the memory is released.
  - Watchdog: wall-clock thread. At (hard - reserve) it kills the running child. At (hard - EXIT_MARGIN) it
    marks the last committed checkpoint as final and ends the process (real runs only).
  - AnytimeRunner: the loop. Every committed checkpoint is a valid final model (I1, I2 of round26_R1).
  - Model26: loads a checkpoint and predicts new rows (exact sum of member columns, then the documented clip).

Model equation (regression, mode "raw", the default):
    s(x)    = b0 + sum_j w_j f_j(x)            (w_j >= 0, sum_j w_j = 1, b0 = 0)
    yhat(x) = min(max(s(x), y_min), y_max)     (y_min, y_max = training y range)
Exact additivity: yhat = b0 + sum_j w_j f_j holds on every row where s(x) is inside [y_min, y_max]. On a clipped
row the model is the clip of an exact additive sum. Model26.predict reports the clipped-row share.
P0 (round 26): the model equation is pred = clip(score, y_min, y_max). The SCORE is the exact additive object
(member columns x stack weights, and their named-subset decompositions). Model26 keeps the two apart:
  score(X), score_parts(X), score_decomposition(X)   -> (a) exact additive SCORE reconstruction (no clip)
  predict(X), reconstruct(X)["prediction"]           -> (b) clipped PREDICTION reconstruction
  reconstruct(X)                                     -> both rebuild gaps, the clipped-row share (low / high), clip size
  export_equation()                                  -> JSON with separate "score" and "prediction" entries
Every checkpoint records score_gap_test, pred_gap_test and the clipped-row shares in stack_info.
Mode "winsor_consistent": f_j is replaced by clip(f_j, lo_j, hi_j) (training 1 % / 99 % quantiles of the OOF
column) in BOTH the fit and the apply. Then the additive terms are the clipped member columns.

Tests: halmodel/tests/test_anytime26.py. Report: report/round26_O5_runtime.md.
"""
from __future__ import annotations

import dataclasses
import hashlib
import importlib
import json
import math
import os
import pickle
import shutil
import stat
import sys
import threading
import time
import traceback
from typing import Callable, Dict, List, Optional

import numpy as np

# ================================================================================================= clocks
EXIT_MARGIN_S = 3.0          # the watchdog ends the process this many seconds before the hard deadline


def process_start_epoch() -> float:
    """Epoch seconds of the start of THIS process (psutil create time). Fallback: import time of this module."""
    try:
        import psutil
        return float(psutil.Process(os.getpid()).create_time())
    except Exception:
        return _IMPORT_EPOCH


_IMPORT_EPOCH = time.time()


class WallClock:
    """Budget clock = wall seconds since the process start + offset (offset = budget already used by an earlier
    regime, for a resume). Not paused by thermal waits: TabArena counts wall time."""

    def __init__(self, t0_epoch: Optional[float] = None, offset: float = 0.0):
        self.t0 = process_start_epoch() if t0_epoch is None else float(t0_epoch)
        self.offset = float(offset)

    def now(self) -> float:
        return time.time() - self.t0 + self.offset

    def sleep(self, s):
        time.sleep(s)


class FakeClock:
    """Test clock. Actions advance it by their declared cost."""

    def __init__(self, t: float = 0.0):
        self.t = float(t)
        self.offset = 0.0

    def now(self) -> float:
        return self.t

    def advance(self, dt):
        self.t += float(dt)

    def sleep(self, s):
        self.t += s


# ================================================================================================= regimes
@dataclasses.dataclass(frozen=True)
class Regime:
    """name; hard_s = hard wall deadline from process start (sum over regimes for a resume); reserve_s = finalisation
    reserve (no action may run past hard_s - reserve_s); soft_frac: no NON-protected action starts after
    soft_frac x hard_s; z: start gate uses the q(z) estimate (z = 1: q84); saturation: (k, eps) = stop after k
    consecutive finished actions that each lower the cross-fitted stack OOF RMSE by less than eps (relative);
    None = no saturation stop."""
    name: str
    hard_s: float
    reserve_s: float = 60.0
    soft_frac: float = 0.75
    z: float = 1.0
    saturation: Optional[tuple] = None

    @property
    def stop_at(self) -> float:
        return self.hard_s - self.reserve_s

    @property
    def soft_at(self) -> float:
        return self.soft_frac * self.hard_s


FAST = Regime("fast", 300.0, 60.0, 0.9, 1.0, None)
STANDARD = Regime("standard", 3600.0, 60.0, 0.75, 1.0, None)
FULL = Regime("full", 14400.0, 60.0, 0.95, 1.0, (3, 1e-3))
REGIMES = {r.name: r for r in (FAST, STANDARD, FULL)}


# ================================================================================================= actions
@dataclasses.dataclass
class Action:
    """One action = one complete column (OOF over the outer folds + a fitted predictor).
    aid: unique id ("E4@1024"); family: cost family; fn: "module:function" that fits it (child side);
    params: plain dict (json); regimes: names of the regimes that list it; protected: starts whenever the clock is
    before stop_at (cap = time left); ladder: (base, M) for a landmark rung (label rule ladder_next)."""
    aid: str
    family: str
    fn: str
    params: dict = dataclasses.field(default_factory=dict)
    block: int = 0
    regimes: tuple = ("fast", "standard", "full")
    protected: bool = False
    ladder: Optional[tuple] = None

    def to_json(self):
        return dataclasses.asdict(self)


# ================================================================================================= cost model
@dataclasses.dataclass
class Estimate:
    seconds: float
    sd_log: float
    source: str                 # "law", "law*online", "fallback"
    reason: Optional[str] = None
    law_seconds: Optional[float] = None   # the law value before the online factor (for the online ratio)

    def q(self, z: float) -> float:
        return self.seconds * math.exp(z * self.sd_log)


# Explicit conservative fallback (laptop seconds at n = 10 000, M = 4096; log sd 1.0). Used only when a law gives no
# valid number. Scaled up (never down) by a label-free size factor, so a large task never gets a small allowance.
FALLBACK_BASE_S = {"LINEAR": 120.0, "ADDITIVE": 1200.0, "KERNEL": 900.0, "HAL": 2400.0, "PAIRWISE": 3600.0,
                   "fake": 100.0}
FALLBACK_DEFAULT_S = 3600.0
FALLBACK_SD = 1.0
MAX_VALID_S = 1e7


def fallback_estimate(family: str, n: int, M: Optional[int] = None, reason: str = "") -> Estimate:
    base = FALLBACK_BASE_S.get(family, FALLBACK_DEFAULT_S)
    f = max(1.0, n / 1e4)
    if M:
        f *= max(1.0, (M / 4096.0) ** 2)
    return Estimate(float(base * f), FALLBACK_SD, "fallback", reason or "no valid law")


def valid_seconds(x) -> bool:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return False
    return math.isfinite(x) and 0.0 < x < MAX_VALID_S


class CostModel26:
    """laws: family -> callable(params: dict, shape: dict) -> (seconds, sd_log). A law may raise, return NaN / inf /
    <= 0 / None: then the family fallback is used and the reason is recorded. The online factor (measured /
    predicted, geometric mean of the finished actions of the family, clipped to [1/4, 4]) multiplies later
    estimates of that family."""

    def __init__(self, laws: Dict[str, Callable], online: bool = True):
        self.laws = dict(laws)
        self.online = online
        self.ratios: Dict[str, List[float]] = {}
        self.log: List[dict] = []

    def estimate(self, action: Action, shape: dict) -> Estimate:
        n = int(shape.get("n", 1) or 1)
        M = action.params.get("M")
        law = self.laws.get(action.family)
        if law is None:
            e = fallback_estimate(action.family, n, M, f"no law for family {action.family}")
        else:
            try:
                out = law(action.params, shape)
                sec, sd = (out if isinstance(out, (tuple, list)) else (out, FALLBACK_SD))
                if not valid_seconds(sec):
                    e = fallback_estimate(action.family, n, M, f"law gave invalid seconds {sec!r}")
                elif sd is None or not (math.isfinite(float(sd)) and float(sd) >= 0):
                    e = Estimate(float(sec), FALLBACK_SD, "law", f"invalid sd {sd!r}: sd set to {FALLBACK_SD}")
                else:
                    e = Estimate(float(sec), float(sd), "law")
            except Exception as ex:   # noqa: BLE001 - any law failure goes to the fallback
                e = fallback_estimate(action.family, n, M, f"law raised {ex!r}"[:200])
        if self.online and e.source == "law" and self.ratios.get(action.family):
            r = self.ratios[action.family]
            f = float(np.clip(math.exp(float(np.mean(np.log(r)))), 0.25, 4.0))
            e = Estimate(e.seconds * f, e.sd_log, "law*online", f"online factor {f:.3f} from {len(r)} action(s)",
                         law_seconds=e.seconds)
        elif e.source == "law":
            e.law_seconds = e.seconds
        self.log.append(dict(aid=action.aid, family=action.family, seconds=round(e.seconds, 3), sd=e.sd_log,
                             source=e.source, reason=e.reason))
        return e

    def observe(self, family: str, measured: float, predicted: float, source: str):
        if source.startswith("law") and valid_seconds(measured) and valid_seconds(predicted):
            self.ratios.setdefault(family, []).append(float(measured) / float(predicted))


# ================================================================================================= stack
def _dedup_groups(Z, tol=1e-9):
    from halmodel.stack_dedup import dedup_groups
    return dedup_groups(Z, "raw", tol)


def _fit_convex(Z, y):
    from superlearner.nested import fit_weights
    return np.asarray(fit_weights(Z, y), float)


class Stack26:
    """Convex regression stack with ONE column transform for fit and apply.
    mode "raw": no column transform. mode "winsor_consistent": column j is clipped to its training OOF quantiles
    (q, 1 - q) in the fit AND in the apply. Output: clip to the training y range (documented; exact additivity
    holds on the non-clipped rows)."""

    def __init__(self, mode: str = "raw", q: float = 0.01):
        if mode not in ("raw", "winsor_consistent"):
            raise ValueError(mode)
        self.mode, self.q = mode, float(q)

    def transform(self, st, Z):
        Z = np.asarray(Z, float)
        if st["mode"] == "winsor_consistent":
            return np.clip(Z, np.asarray(st["lo"]), np.asarray(st["hi"]))
        return Z

    def fit(self, Z, y) -> dict:
        Z = np.asarray(Z, float)
        y = np.asarray(y, float)
        M = Z.shape[1]
        st = dict(mode=self.mode, q=self.q, b0=0.0, y_range=[float(y.min()), float(y.max())])
        if self.mode == "winsor_consistent":
            st["lo"] = np.quantile(Z, self.q, axis=0).tolist()
            st["hi"] = np.quantile(Z, 1 - self.q, axis=0).tolist()
        Zt = self.transform(st, Z)
        groups = _dedup_groups(Zt)
        reps = [g[0] for g in groups]
        sc = float(np.std(y)) or 1.0
        wr = _fit_convex(Zt[:, reps] / sc, y / sc) if len(reps) > 1 else np.ones(1)
        w = np.zeros(M)
        for wv, g in zip(wr, groups):          # a twin group shares its representative's weight equally
            for j in g:
                w[j] = wv / len(g)
        w[w < 1e-12] = 0.0
        st.update(w=w.tolist(), groups=groups)
        return st

    def raw_score(self, st, Z):
        return st["b0"] + self.transform(st, Z) @ np.asarray(st["w"], float)

    def predict(self, st, Z):
        s = self.raw_score(st, Z)
        lo, hi = st["y_range"]
        out = np.clip(s, lo, hi)
        return out, (out != s)

    def crossfit(self, Z, y, foldid):
        """Cross-fitted stack OOF (training diagnostic; optimistic after adaptive choices)."""
        Z, y = np.asarray(Z, float), np.asarray(y, float)
        out = np.zeros(len(y))
        for v in np.unique(foldid):
            tr = foldid != v
            st = self.fit(Z[tr], y[tr])
            out[~tr] = self.predict(st, Z[~tr])[0]
        return out


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(p, float)) ** 2)))


# ================================================================================================= checkpoint store
def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def atomic_write_bytes(path, data: bytes):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_json(path, obj):
    atomic_write_bytes(path, json.dumps(obj, indent=1, default=_json_default).encode())


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if dataclasses.is_dataclass(o):
        return dataclasses.asdict(o)
    return str(o)


class CheckpointStore:
    """Directory layout:
        state.json            commit pointer (written LAST, atomic replace). Holds seq, plan, records, stack,
                              the column file name and the member files with their sha256.
        cols_<seq>.npz        y, foldid, oof__<aid>, test__<aid> (test columns only when test X was given)
        members/<aid>.pkl     fitted predictor of one action (written once, never changed)
    A reader that sees state.json sees a complete checkpoint: every file it names was written before it.
    The two last cols files are kept; older ones are removed after the commit."""

    def __init__(self, root: str):
        self.root = root
        os.makedirs(os.path.join(root, "members"), exist_ok=True)
        self.lock = threading.Lock()

    @property
    def state_path(self):
        return os.path.join(self.root, "state.json")

    def exists(self) -> bool:
        return os.path.exists(self.state_path)

    def load_state(self) -> dict:
        with open(self.state_path) as f:
            return json.load(f)

    def write_member(self, aid: str, model_bytes: bytes) -> dict:
        p = os.path.join(self.root, "members", f"{_safe(aid)}.pkl")
        if os.path.exists(p):
            st = self.load_state() if self.exists() else {}
            if aid in st.get("members", {}):
                raise FileExistsError(f"member file {p} is committed; a member is written once")
            os.remove(p)                  # stale file of a process killed before its commit (in-place resume)
        atomic_write_bytes(p, model_bytes)
        return dict(file=os.path.relpath(p, self.root).replace("\\", "/"), sha256=sha256_file(p),
                    bytes=os.path.getsize(p))

    def commit(self, state: dict, cols: Dict[str, np.ndarray]) -> dict:
        with self.lock:
            seq = int(state.get("seq", -1)) + 1
            name = f"cols_{seq}.npz"
            tmp = os.path.join(self.root, name + f".tmp{os.getpid()}.npz")
            np.savez(tmp, **cols)
            os.replace(tmp, os.path.join(self.root, name))
            state = dict(state, seq=seq, cols_file=name, cols_sha256=sha256_file(os.path.join(self.root, name)),
                         committed_epoch=time.time())
            atomic_write_json(self.state_path, state)
            for f in os.listdir(self.root):               # keep the last two column files
                if f.startswith("cols_") and f.endswith(".npz"):
                    try:
                        k = int(f[5:-4])
                    except ValueError:
                        continue
                    if k < seq - 1:
                        try:
                            os.remove(os.path.join(self.root, f))
                        except OSError:
                            pass
            return state

    def load_cols(self, state=None) -> Dict[str, np.ndarray]:
        state = state or self.load_state()
        with np.load(os.path.join(self.root, state["cols_file"])) as z:
            return {k: z[k] for k in z.files}


def _safe(aid):
    return "".join(c if (c.isalnum() or c in "-_.") else "_" for c in aid)


def freeze(src_root: str, dst_root: str) -> dict:
    """Copy the committed checkpoint of src_root to dst_root (a new directory), write MANIFEST.json (sha256 of every
    file) and set the files read-only. Returns the manifest. The frozen directory is the regime artifact."""
    if os.path.exists(dst_root) and os.listdir(dst_root):
        raise FileExistsError(f"{dst_root} is not empty; a frozen artifact is written once")
    st = CheckpointStore(src_root).load_state()
    files = ["state.json", st["cols_file"]] + [m["file"] for m in st.get("members", {}).values()]
    os.makedirs(os.path.join(dst_root, "members"), exist_ok=True)
    man = dict(frozen_epoch=time.time(), source=os.path.abspath(src_root), files={})
    for f in files:
        s, d = os.path.join(src_root, f), os.path.join(dst_root, f)
        shutil.copyfile(s, d)
        man["files"][f] = sha256_file(d)
    atomic_write_json(os.path.join(dst_root, "MANIFEST.json"), man)
    for f in list(man["files"]) + ["MANIFEST.json"]:
        os.chmod(os.path.join(dst_root, f), stat.S_IREAD)
    return man


def verify_frozen(root: str) -> dict:
    """sha256 of every file named in MANIFEST.json; ok = all equal and no file is writable."""
    with open(os.path.join(root, "MANIFEST.json")) as f:
        man = json.load(f)
    bad = {}
    for f, h in man["files"].items():
        p = os.path.join(root, f)
        if not os.path.exists(p):
            bad[f] = "missing"
        elif sha256_file(p) != h:
            bad[f] = "sha256 mismatch"
        elif os.access(p, os.W_OK):
            bad[f] = "writable"
    return dict(ok=not bad, bad=bad, n_files=len(man["files"]))


def seed_from_frozen(frozen_root: str, new_root: str) -> dict:
    """Start a resume directory from a frozen artifact. The frozen files are only READ (copied); the new directory
    gets writable copies. Returns the copied state."""
    v = verify_frozen(frozen_root)
    if not v["ok"]:
        raise RuntimeError(f"frozen artifact {frozen_root} failed verification: {v['bad']}")
    if os.path.exists(new_root) and os.listdir(new_root):
        raise FileExistsError(f"{new_root} is not empty")
    os.makedirs(os.path.join(new_root, "members"), exist_ok=True)
    with open(os.path.join(frozen_root, "MANIFEST.json")) as f:
        man = json.load(f)
    for rel in man["files"]:
        d = os.path.join(new_root, rel)
        shutil.copyfile(os.path.join(frozen_root, rel), d)
        os.chmod(d, stat.S_IREAD | stat.S_IWRITE)
    return CheckpointStore(new_root).load_state()


# ================================================================================================= model artifact
class Model26:
    """Predict from a committed checkpoint alone: load the member predictors, apply the stack, clip."""

    def __init__(self, root: str):
        self.root = root
        self.state = CheckpointStore(root).load_state()
        st = self.state.get("stack")
        self.members = []
        if st:
            for aid in self.state["stack_members"]:
                m = self.state["members"][aid]
                p = os.path.join(root, m["file"])
                if sha256_file(p) != m["sha256"]:
                    raise RuntimeError(f"member file {p}: sha256 mismatch")
                with open(p, "rb") as f:
                    self.members.append((aid, pickle.load(f)))
        self.stack = st

    def member_columns(self, X) -> np.ndarray:
        return np.column_stack([np.asarray(m.predict(X), float).ravel() for _, m in self.members])

    # ---- (a) exact additive SCORE and (b) clipped PREDICTION are separate objects (P0 item 4)
    def _S(self):
        return Stack26(self.stack["mode"], self.stack.get("q", 0.01))

    def score(self, X, Z=None) -> np.ndarray:
        """(a) SCORE s(x) = b0 + sum_j w_j f_j(x). No clip. This is the exact additive object."""
        if not self.stack:
            return np.full(len(X), float(self.state["prior"]))
        Z = self.member_columns(X) if Z is None else Z
        return self._S().raw_score(self.stack, Z)

    def score_parts(self, X, Z=None) -> dict:
        """Weighted member terms w_j f_j(x) (mode winsor_consistent: w_j clip(f_j, lo_j, hi_j)). Their sum + b0 is
        the SCORE exactly."""
        if not self.stack:
            return dict(b0=float(self.state["prior"]), terms={})
        Z = self.member_columns(X) if Z is None else Z
        P = self._S().transform(self.stack, Z) * np.asarray(self.stack["w"], float)
        return dict(b0=float(self.stack["b0"]), terms={aid: P[:, j] for j, (aid, _) in enumerate(self.members)})

    def score_decomposition(self, X) -> dict:
        """Named-subset decomposition of the SCORE: part_S(x) = sum_j w_j f_{j,S}(x). A member with decompose(X)
        (dict subset -> column, summing to its predict) gives its subsets; any other member is one part
        "member:<aid>". Returns dict(parts, b0, gap): gap = max |b0 + sum_S part_S - score| (exact: ~1e-12).
        Mode winsor_consistent clips whole member columns, so only mode raw has a subset decomposition."""
        if not self.stack:
            return dict(parts={}, b0=float(self.state["prior"]), gap=0.0)
        if self.stack["mode"] != "raw":
            raise ValueError("subset decomposition needs stack mode raw")
        w = np.asarray(self.stack["w"], float)
        parts = {}
        for j, (aid, m) in enumerate(self.members):
            if w[j] == 0.0:
                continue
            dec = m.decompose(X) if hasattr(m, "decompose") else {f"member:{aid}": m.predict(X)}
            for S, v in dec.items():
                parts[S] = parts.get(S, 0.0) + w[j] * np.asarray(v, float).ravel()
        s = self.score(X)
        tot = float(self.stack["b0"]) + (np.sum(list(parts.values()), axis=0) if parts else 0.0)
        return dict(parts=parts, b0=float(self.stack["b0"]),
                    gap=float(np.max(np.abs(tot - s))) if len(s) else 0.0)

    def reconstruct(self, X) -> dict:
        """Both reconstructions from the member columns alone.
        score_rebuild = b0 + sum_j (w_j f_j)        -> score_gap = max |score_rebuild - score|   (exact, all rows)
        pred_rebuild  = clip(score_rebuild, y range) -> pred_gap  = max |pred_rebuild - predict| (exact, all rows)
        unclipped rows: prediction == score; clipped rows: prediction = y_min or y_max, and the SCORE is still the
        exact additive object. Also the clipped-row share and the clip size |prediction - score|."""
        if not self.stack:
            p = self.predict(X)
            return dict(kind="prior", score=p, prediction=p, clipped=np.zeros(len(p), bool), clipped_share=0.0,
                        n_clipped=0, score_gap=0.0, pred_gap=0.0)
        Z = self.member_columns(X)
        s = self.score(X, Z)
        sp = self.score_parts(X, Z)
        rebuild = sp["b0"] + (np.sum(list(sp["terms"].values()), axis=0) if sp["terms"] else 0.0)
        lo, hi = self.stack["y_range"]
        pred, clipped = self._S().predict(self.stack, Z)
        d = np.abs(pred - s)
        return dict(kind="stack", score=s, prediction=pred, clipped=clipped, terms=sp["terms"], b0=sp["b0"],
                    score_gap=float(np.max(np.abs(rebuild - s))) if len(s) else 0.0,
                    pred_gap=float(np.max(np.abs(np.clip(rebuild, lo, hi) - pred))) if len(s) else 0.0,
                    unclipped_pred_eq_score=bool(np.all(pred[~clipped] == s[~clipped])),
                    clipped_share=float(np.mean(clipped)) if len(s) else 0.0, n_clipped=int(clipped.sum()),
                    n_clipped_low=int(np.sum(s < lo)), n_clipped_high=int(np.sum(s > hi)),
                    clip_size_max=float(d.max()) if len(d) else 0.0,
                    clip_size_mean_clipped=float(d[clipped].mean()) if clipped.any() else 0.0)

    def export_equation(self) -> dict:
        """Plain-JSON model equation. SCORE and PREDICTION are separate entries."""
        if not self.stack:
            return dict(kind="prior", prediction=dict(value=float(self.state["prior"])))
        st = self.stack
        terms = [dict(aid=aid, w=float(w)) for (aid, _), w in zip(self.members, st["w"])]
        sc = dict(equation="s(x) = b0 + sum_j w_j g_j(x)", b0=float(st["b0"]), terms=terms, mode=st["mode"],
                  g="g_j = f_j (mode raw)" if st["mode"] == "raw" else "g_j = clip(f_j, lo_j, hi_j)")
        if st["mode"] != "raw":
            sc.update(lo=st["lo"], hi=st["hi"])
        routed = {aid: m.router_export for aid, m in self.members if hasattr(m, "router_export")}
        return dict(kind="stack", score=sc,
                    prediction=dict(equation="yhat(x) = min(max(s(x), y_min), y_max)", y_min=float(st["y_range"][0]),
                                    y_max=float(st["y_range"][1]),
                                    note="exact additivity of yhat holds only where y_min <= s(x) <= y_max; the "
                                         "SCORE s(x) is exact additive on every row"),
                    routed_members=routed, stack_info=self.state.get("stack_info"))

    def predict(self, X, return_info=False):
        """(b) PREDICTION yhat(x) = clip(score, y_min, y_max)."""
        if not self.stack:
            p = np.full(len(X), float(self.state["prior"]))
            return (p, dict(clipped_share=0.0, kind="prior")) if return_info else p
        S = self._S()
        Z = self.member_columns(X)
        out, clipped = S.predict(self.stack, Z)
        if return_info:
            parts = S.transform(self.stack, Z) * np.asarray(self.stack["w"], float)
            gap = float(np.max(np.abs(self.stack["b0"] + parts.sum(1) - S.raw_score(self.stack, Z)))) if len(Z) else 0.0
            return out, dict(clipped_share=float(np.mean(clipped)) if len(out) else 0.0, n_clipped=int(clipped.sum()),
                             additivity_gap_unclipped=gap, score_gap=gap, kind="stack")
        return out


# ================================================================================================= executors
class ActionKilled(RuntimeError):
    pass


class NotApplicable(RuntimeError):
    pass


def resolve(fn: str):
    mod, name = fn.split(":")
    return getattr(importlib.import_module(mod), name)


def _child_main(fn, data_path, action_json, out_path, threads):
    """Child process: load the shared training data, fit one action, write {oof, te, model_bytes, info}."""
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(k, str(threads))
    try:
        with open(data_path, "rb") as f:
            data = pickle.load(f)
        res = resolve(fn)(data, action_json)
    except NotApplicable as e:
        print(f"NotApplicable: {e}", flush=True)
        sys.exit(3)
    try:
        import psutil
        res.setdefault("info", {})["child_peak_rss_gb"] = round(psutil.Process().memory_info().peak_wset / 2 ** 30, 3) \
            if hasattr(psutil.Process().memory_info(), "peak_wset") else None
    except Exception:
        pass
    info = res.setdefault("info", {})
    blob = dict(oof=np.asarray(res["oof"], float), te=None if res.get("te") is None else np.asarray(res["te"], float),
                model_bytes=dump_model(res["model"], info), info=info)
    atomic_write_bytes(out_path, pickle.dumps(blob, protocol=4))


def dump_model(model, info=None) -> bytes:
    """pickle; a predictor with a runtime-made class (E3: comp_fast makes its fast classes with type()) goes through
    cloudpickle (class by value). Both load with pickle.load (cloudpickle must be installed to load the second)."""
    try:
        b = pickle.dumps(model, protocol=4)
        ser = "pickle"
    except Exception:
        import cloudpickle
        b = cloudpickle.dumps(model, protocol=4)
        ser = "cloudpickle"
    if info is not None:
        info["serializer"] = ser
        info["model_bytes"] = len(b)
    return b


def kill_tree(pid) -> dict:
    """Kill a process and all its descendants. Then check that none is alive and how much memory came back."""
    import psutil
    t0 = time.perf_counter()
    try:
        p = psutil.Process(pid)
        procs = [p] + p.children(recursive=True)
    except psutil.Error:
        procs = []
    rss = 0.0
    for q in procs:
        try:
            rss += q.memory_info().rss
        except psutil.Error:
            pass
    avail0 = psutil.virtual_memory().available
    for q in reversed(procs):
        try:
            q.kill()
        except psutil.Error:
            pass
    gone, alive = psutil.wait_procs(procs, timeout=20)
    time.sleep(0.5)
    avail1 = psutil.virtual_memory().available
    gpu_left = None
    try:                                       # GPU: no killed pid may still hold a CUDA context
        import subprocess
        o = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=15).stdout
        pids = {q.pid for q in procs}
        gpu_left = [ln.strip() for ln in o.splitlines() if ln.split(",")[0].strip().isdigit()
                    and int(ln.split(",")[0]) in pids]
    except Exception:
        pass
    return dict(killed_pids=[q.pid for q in procs], alive_after_kill=[q.pid for q in alive], gpu_ctx_left=gpu_left,
                rss_before_kill_gb=round(rss / 2 ** 30, 3),
                avail_gain_gb=round((avail1 - avail0) / 2 ** 30, 3), kill_s=round(time.perf_counter() - t0, 3))


class ChildExecutor:
    """Runs one action in a spawned child. run() returns when the child ends, the cap passes, or kill() is called
    (watchdog). The cap kill takes the whole process tree."""

    def __init__(self, data_path: str, work_dir: str, threads: int = 4, poll_s: float = 0.2):
        self.data_path, self.work_dir, self.threads, self.poll_s = data_path, work_dir, threads, poll_s
        self._proc = None
        self._kill = threading.Event()
        self.kill_info = None

    def kill(self):
        self._kill.set()

    def run(self, action: Action, cap_s: float, clock) -> dict:
        import multiprocessing as mp
        out = os.path.join(self.work_dir, f"_out_{_safe(action.aid)}.pkl")
        if os.path.exists(out):
            os.remove(out)
        ctx = mp.get_context("spawn")
        self._kill.clear()
        t0 = clock.now()
        pr = ctx.Process(target=_child_main, args=(action.fn, self.data_path, action.to_json(), out, self.threads),
                         daemon=True)
        pr.start()
        self._proc = pr
        reason = None
        while True:
            pr.join(self.poll_s)
            if not pr.is_alive():
                break
            if self._kill.is_set():
                reason = "killed_deadline"
            elif clock.now() - t0 > cap_s:
                reason = "killed_cap"
            if reason:
                self.kill_info = kill_tree(pr.pid)
                pr.join(5)
                break
        self._proc = None
        sec = clock.now() - t0
        if reason:
            return dict(status=reason, seconds=sec, kill=self.kill_info)
        if pr.exitcode == 3:
            return dict(status="not_applicable", seconds=sec)
        if pr.exitcode != 0 or not os.path.exists(out):
            return dict(status="error", seconds=sec, error=f"child exit code {pr.exitcode}")
        with open(out, "rb") as f:
            blob = pickle.load(f)
        os.remove(out)
        return dict(status="ok", seconds=sec, **blob)


class InlineExecutor:
    """Test executor: the action function runs in this process. With a FakeClock the action declares its cost in
    params['cost_s']; past the cap the action is reported killed and the clock moves by the cap only."""

    def __init__(self, data: dict):
        self.data = data
        self.kill_info = None

    def kill(self):
        pass

    def run(self, action: Action, cap_s: float, clock) -> dict:
        t0 = clock.now()
        cost = action.params.get("cost_s")
        if isinstance(clock, FakeClock) and cost is not None:
            if cost > cap_s:
                clock.advance(cap_s)
                return dict(status="killed_cap", seconds=cap_s, kill=dict(alive_after_kill=[]))
            clock.advance(cost)
        try:
            res = resolve(action.fn)(self.data, action.to_json())
        except NotApplicable:
            return dict(status="not_applicable", seconds=clock.now() - t0)
        except Exception as e:  # noqa: BLE001
            return dict(status="error", seconds=clock.now() - t0, error=repr(e)[:300])
        return dict(status="ok", seconds=clock.now() - t0, oof=np.asarray(res["oof"], float),
                    te=None if res.get("te") is None else np.asarray(res["te"], float),
                    model_bytes=pickle.dumps(res["model"], protocol=4), info=res.get("info", {}))


# ================================================================================================= runner
CAP_MIN_S = 30.0


class AnytimeRunner:
    """The anytime loop over a FINITE action list.

    For each action in order: skip when done (resume); stop at the deadline; ladder rule for rungs; start gate
    (protected: clock < stop_at; else clock < soft_at and clock + q(z) <= stop_at); run with cap
    min(max(CAP_MIN_S, est x exp(2 sd)), stop_at - clock); on success validate the column, write the member file,
    refit the stack on ALL finished columns, and commit the checkpoint. Saturation (Full) ends the run early.
    End reasons: exhausted, saturated, deadline."""

    def __init__(self, *, actions: List[Action], data: dict, store: CheckpointStore, regime: Regime,
                 cost: CostModel26, executor, clock, shape: dict, stack_mode: str = "raw",
                 log: Callable = print, watchdog: bool = False, exit_fn: Callable = None, resume_state=None,
                 progress: bool = True, extra_state: dict = None):
        self.actions, self.data, self.store, self.regime = list(actions), data, store, regime
        self.cost, self.ex, self.clock, self.shape = cost, executor, clock, shape
        self.stack = Stack26(stack_mode)
        self.log = log
        self.y = np.asarray(data["y"], float)
        self.foldid = np.asarray(data["foldid"])
        self.has_test = data.get("Xt") is not None
        self.exit_fn = exit_fn or (lambda code: os._exit(code))
        self.use_watchdog = watchdog
        self.progress = progress
        self.extra_state = dict(extra_state or {})
        self.timers = dict(stack_s=0.0, crossfit_s=0.0, commit_s=0.0, member_write_s=0.0, gate_s=0.0)
        self._done_flag = threading.Event()
        self._wd_state = dict(phase="init")
        if resume_state is not None:
            self.state = resume_state
            self.cols = store.load_cols(resume_state)
            self.state.setdefault("history", []).append(dict(event="resume", regime=regime.name,
                                                             clock_s=round(clock.now(), 3)))
        else:
            self.state = dict(seq=-1, regime=regime.name, records=[], members={}, stack=None, stack_members=[],
                              prior=float(np.mean(self.y)), history=[], arc=[])
            self.cols = dict(y=self.y, foldid=self.foldid)
        self.state.update(regime=regime.name, regime_def=dataclasses.asdict(regime), shape=shape,
                          plan=[a.to_json() for a in self.actions], stack_mode=stack_mode, **self.extra_state)

    # ------------------------------------------------------------------ helpers
    def _done_ids(self):
        return [r["aid"] for r in self.state["records"] if r["status"] == "ok"]

    def _rec(self, **kw):
        self.state["records"].append(kw)

    def _refit_stack(self):
        ok = self.state["stack_members"]
        Z = np.column_stack([self.cols[f"oof__{a}"] for a in ok])
        t = time.perf_counter()
        st = self.stack.fit(Z, self.y)
        self.timers["stack_s"] += time.perf_counter() - t
        t = time.perf_counter()
        cf = self.stack.crossfit(Z, self.y, self.foldid)
        self.timers["crossfit_s"] += time.perf_counter() - t
        _, clipped_tr = self.stack.predict(st, Z)
        info = dict(oof_rmse_crossfit=rmse(self.y, cf), n_cols=len(ok),
                    clipped_share_train=float(np.mean(clipped_tr)),
                    clipped_share_crossfit=float(np.mean((cf <= st["y_range"][0]) | (cf >= st["y_range"][1]))))
        if self.has_test:
            T = np.column_stack([self.cols[f"test__{a}"] for a in ok])
            out, cl = self.stack.predict(st, T)
            self.cols["final_test"] = out
            info["clipped_share_test"] = float(np.mean(cl))
            parts = self.stack.transform(st, T) * np.asarray(st["w"])
            s = self.stack.raw_score(st, T)
            rebuild = st["b0"] + parts.sum(1)
            info["additivity_gap_test_unclipped"] = float(np.max(np.abs(rebuild - s)))
            # (a) SCORE rebuild and (b) PREDICTION rebuild are recorded separately (P0 item 4)
            info["score_gap_test"] = info["additivity_gap_test_unclipped"]
            info["pred_gap_test"] = float(np.max(np.abs(np.clip(rebuild, *st["y_range"]) - out)))
            info["clipped_low_test"] = int(np.sum(s < st["y_range"][0]))
            info["clipped_high_test"] = int(np.sum(s > st["y_range"][1]))
            info["clip_size_max_test"] = float(np.max(np.abs(out - s))) if len(s) else 0.0
        self.state["stack"] = st
        self.state["stack_info"] = info
        return info

    def _commit(self, final=False, end_reason=None):
        t = time.perf_counter()
        self.state["final"] = bool(final)
        if end_reason:
            self.state["end_reason"] = end_reason
        self.state["clock_s"] = round(self.clock.now(), 3)
        self.state["timers"] = {k: round(v, 3) for k, v in self.timers.items()}
        self.state["cost_log"] = self.cost.log[-200:]
        self.state = self.store.commit(self.state, self.cols)
        self.timers["commit_s"] += time.perf_counter() - t

    # ------------------------------------------------------------------ watchdog
    def _watchdog(self):
        """Wall-clock guard. stop_at: kill the running child. hard - EXIT_MARGIN: the last committed checkpoint is the
        model; write FINAL marker and end the process (the main thread may be stuck outside a child)."""
        r = self.regime
        killed = False
        while not self._done_flag.is_set():
            now = self.clock.now()
            if now >= r.stop_at and not killed:
                self.ex.kill()
                killed = True
            if now >= r.hard_s - EXIT_MARGIN_S:
                try:
                    st = self.store.load_state() if self.store.exists() else None
                    atomic_write_json(os.path.join(self.store.root, "FINAL.json"),
                                      dict(by="watchdog", clock_s=round(now, 3), phase=self._wd_state.get("phase"),
                                           seq=None if st is None else st["seq"]))
                    if hasattr(self.ex, "_proc") and self.ex._proc is not None:
                        kill_tree(self.ex._proc.pid)
                finally:
                    self.exit_fn(0)
                return
            time.sleep(0.25)

    # ------------------------------------------------------------------ main loop
    def run(self) -> dict:
        r = self.regime
        if self.use_watchdog:
            threading.Thread(target=self._watchdog, daemon=True).start()
        if self.state["seq"] < 0:
            self._commit()                                   # checkpoint 0: the prior (mean) model
        bar = None
        if self.progress:
            try:
                from tqdm.auto import tqdm
                bar = tqdm(total=len(self.actions), desc=f"r26 {r.name}", mininterval=1.0)
            except Exception:
                bar = None
        end_reason, quiet = "exhausted", 0
        done = set(self._done_ids())
        # saturation counter continues from the history of a resumed run
        last_rmse = self.state.get("stack_info", {}).get("oof_rmse_crossfit")
        for a in self.actions:
            if bar:
                bar.update(1)
            if a.aid in done or any(x["aid"] == a.aid and x["status"] in ("not_applicable",) for x in
                                    self.state["records"]):
                continue
            now = self.clock.now()
            if now >= r.stop_at:
                end_reason = "deadline"
                self._rec(aid=a.aid, status="skipped_deadline", start_clock_s=round(now, 3))
                continue
            self._wd_state["phase"] = f"gate {a.aid}"
            if a.ladder is not None:
                go, why = self._ladder_ok(a)
                if not go:
                    self._rec(aid=a.aid, status="skipped_ladder", reason=why, start_clock_s=round(now, 3))
                    continue
            est = self.cost.estimate(a, self.shape)
            q = est.q(r.z)
            if not a.protected:
                if now >= r.soft_at:
                    self._rec(aid=a.aid, status="skipped_soft", start_clock_s=round(now, 3), est_s=est.seconds)
                    continue
                if now + q > r.stop_at:
                    self._rec(aid=a.aid, status="skipped_estimate", start_clock_s=round(now, 3),
                              est_s=round(est.seconds, 3), q_s=round(q, 3), est_source=est.source,
                              est_reason=est.reason)
                    continue
            cap = max(1.0, min(max(CAP_MIN_S, est.seconds * math.exp(2.0 * est.sd_log)), r.stop_at - now))
            if a.protected:
                cap = max(1.0, r.stop_at - now)
            self._wd_state["phase"] = f"run {a.aid}"
            res = self.ex.run(a, cap, self.clock)
            end = self.clock.now()
            rec = dict(aid=a.aid, family=a.family, status=res["status"], start_clock_s=round(now, 3),
                       end_clock_s=round(end, 3), seconds=round(res["seconds"], 3), est_s=round(est.seconds, 3),
                       q_s=round(q, 3), est_source=est.source, est_reason=est.reason, cap_s=round(cap, 3),
                       params=a.params)
            if res["status"] in ("killed_cap", "killed_deadline"):
                rec["kill"] = res.get("kill")
            if res["status"] == "error":
                rec["error"] = res.get("error")
            if res["status"] == "ok":
                bad = self._validate(res)
                if bad:
                    rec.update(status="rejected", reason=bad)
                elif end > r.stop_at:
                    rec.update(status="over_deadline")
                else:
                    self._wd_state["phase"] = f"commit {a.aid}"
                    t = time.perf_counter()
                    rec["member"] = self.store.write_member(a.aid, res["model_bytes"])
                    self.timers["member_write_s"] += time.perf_counter() - t
                    self.state["members"][a.aid] = rec["member"]
                    self.cols[f"oof__{a.aid}"] = res["oof"]
                    if self.has_test and res.get("te") is not None:
                        self.cols[f"test__{a.aid}"] = res["te"]
                    self.state["stack_members"].append(a.aid)
                    rec["info"] = res.get("info", {})
                    rec["oof_member_rmse"] = rmse(self.y, res["oof"])
                    si = self._refit_stack()
                    rec["stack"] = dict(si, w=self.state["stack"]["w"])
                    self.cost.observe(a.family, res["seconds"], est.law_seconds, est.source)
                    gain = None if last_rmse is None else (last_rmse - si["oof_rmse_crossfit"]) / last_rmse
                    rec["stack_gain_rel"] = gain
                    last_rmse = si["oof_rmse_crossfit"]
                    self.state["arc"].append(dict(aid=a.aid, clock_s=round(self.clock.now(), 3),
                                                  oof_rmse_crossfit=si["oof_rmse_crossfit"], gain=gain))
                    quiet = quiet + 1 if (gain is not None and gain < (r.saturation or (0, 0))[1]) else 0
            self._rec(**rec)
            self._wd_state["phase"] = f"commit-state {a.aid}"
            self._commit()
            self.log(f"[r26 {r.name}] {a.aid}: {rec['status']} {rec['seconds']:.1f} s (est {est.seconds:.0f}, "
                     f"{est.source}) clock {self.clock.now():.0f} s")
            if r.saturation and quiet >= r.saturation[0]:
                end_reason = "saturated"
                break
        if bar:
            bar.close()
        if end_reason == "exhausted" and any(x["status"] == "skipped_deadline" for x in self.state["records"]):
            end_reason = "deadline"
        self._wd_state["phase"] = "final"
        self._commit(final=True, end_reason=end_reason)
        self._done_flag.set()
        return self.state

    def _validate(self, res) -> Optional[str]:
        oof = np.asarray(res["oof"], float)
        if oof.shape != self.y.shape:
            return f"oof shape {oof.shape} != {self.y.shape}"
        if not np.isfinite(oof).all():
            return "non-finite OOF"
        if self.has_test:
            te = res.get("te")
            if te is None or not np.isfinite(np.asarray(te, float)).all():
                return "missing or non-finite test column"
        return None

    def _ladder_ok(self, a: Action):
        """Landmark ladder (label rule, recipe25.ladder_next): rung M of base b runs only when the previous rung
        of b finished and its nested training-OOF gain over the rung before passes R_MIN / KAPPA."""
        from halmodel.recipe25 import ladder_next
        base, M = a.ladder
        hist = []
        for x in self.state["records"]:
            if x.get("status") == "ok" and (x.get("params") or {}).get("base") == base:
                hist.append(dict(M=int(x["params"]["M"]), loss=float(x["oof_member_rmse"]), seconds=x["seconds"],
                                 ok=True))
        if not hist:
            return False, f"no finished lower rung of {base}"
        hist.sort(key=lambda h: h["M"])
        U = int(self.shape.get("U") or self.shape.get("n"))
        rungs = sorted({int(x) for x in self.shape.get("ladder", (512, 1024, 2048, 4096, 8192))})
        nxt, why, _ = ladder_next(hist, U, lambda m: self.cost.estimate(
            dataclasses.replace(a, params=dict(a.params, M=m)), self.shape).seconds,
            self.regime.stop_at - self.clock.now(), rungs)
        return (nxt == M), why if nxt == M else f"ladder: {why} (next {nxt}, this {M})"


# ================================================================================================= test-only fakes
def fake_action(data, a):
    """Test family: a column = y + noise(seed) * scale, or a deterministic feature-linear predictor."""
    p = a["params"]
    X = np.asarray(data["X"], float)
    y = np.asarray(data["y"], float)
    model = FakeLinear(p.get("j", 0), p.get("scale", 1.0), p.get("seed", 0))
    model.fit(X, y)
    oof = np.zeros(len(y))
    for v in np.unique(data["foldid"]):
        tr = data["foldid"] != v
        m = FakeLinear(p.get("j", 0), p.get("scale", 1.0), p.get("seed", 0)).fit(X[tr], y[tr])
        oof[~tr] = m.predict(X[~tr])
    if p.get("noise"):                       # training-column noise only (the predictor stays exact)
        oof = oof + float(p["noise"]) * np.random.default_rng(int(p.get("seed", 0))).standard_normal(len(oof))
    if p.get("nan"):
        oof[0] = np.nan
    if p.get("sleep_s"):
        time.sleep(float(p["sleep_s"]))
    te = None if data.get("Xt") is None else model.predict(np.asarray(data["Xt"], float))
    return dict(oof=oof, te=te, model=model, info=dict(kind="fake"))


class FakeLinear:
    def __init__(self, j, scale, seed):
        self.j, self.scale, self.seed = j, scale, seed

    def fit(self, X, y):
        x = X[:, self.j]
        A = np.column_stack([np.ones(len(x)), x])
        self.coef_ = np.linalg.lstsq(A, y, rcond=None)[0] * self.scale
        return self

    def predict(self, X):
        X = np.asarray(X, float)
        return self.coef_[0] + self.coef_[1] * X[:, self.j]

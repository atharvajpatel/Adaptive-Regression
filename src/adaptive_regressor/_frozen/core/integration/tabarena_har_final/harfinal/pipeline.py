"""HAR Final cheap-pool pipeline: clean -> outer folds -> members (deadline guard) -> nested-OOF stack.

fit() reads only the training frame, the labels and the problem type. predict*() read only the rows they get,
and every step there is a fixed function of one row (fitted maps, kernels against fitted landmarks, fixed
weights). So a row gets the same output alone, in any batch, and in any order (tests/test_inductive.py).

Seeds: random_state seeds the outer folds, the Nystrom landmarks and the D inner folds. random_state None or 0
gives the v16 seeds (folds seed 0, landmarks seed 0 + 11, D inner seeds 100 + k).
"""
from __future__ import annotations

import math
import time
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from .clean import LabelCoder, clean_columns, d_clean, d_encoded
from .members import CMember, DMember, make_folds, metric
from .planner import DeadlinePlanner, TaskShape

DEFAULT_MEMBERS = ("E1", "E7", "E6", "E4", "E5", "E2")
KNOWN_MEMBERS = DEFAULT_MEMBERS


def _log(msg: str) -> None:
    print(f"[HARFinal {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def make_member(name: str, seed: int):
    if name in ("E4", "E5", "E6", "E7"):
        return CMember(name, seed=seed)
    return DMember(name, seed=seed)


class HARFinalPipeline:
    def __init__(self, members=DEFAULT_MEMBERS, time_limit: Optional[float] = None, random_state: Optional[int] = None,
                 use_gpu: Optional[bool] = None, planner_factory: Optional[Callable] = None, verbose: bool = True,
                 clock: Callable[[], float] = time.perf_counter):
        self.members = tuple(members)
        unknown = [m for m in self.members if m not in KNOWN_MEMBERS]
        if unknown:
            raise ValueError(f"unknown HAR Final members {unknown}; known: {KNOWN_MEMBERS}")
        self.time_limit = time_limit
        self.random_state = random_state
        self.use_gpu = use_gpu
        self.planner_factory = planner_factory
        self.verbose = verbose
        self.clock = clock

    # ------------------------------------------------------------------------------------------- fit
    def fit(self, X: pd.DataFrame, y: pd.Series, problem_type: str, t_start: Optional[float] = None):
        from tqdm.auto import tqdm
        t_start = self.clock() if t_start is None else t_start
        tm: Dict[str, float] = {}
        t = self.clock()
        seed = 0 if self.random_state is None else int(self.random_state)
        self.problem_type = problem_type
        Xc = clean_columns(X)
        self.columns_ = list(Xc.columns)
        self.coder_ = LabelCoder().fit(y, problem_type)
        yc = self.coder_.transform(y)
        K = len(self.coder_.classes_) if problem_type == "multiclass" else (2 if problem_type == "binary" else 0)
        self.n_classes_ = K
        foldid = make_folds(yc, problem_type, seed=seed)
        gpu = self.use_gpu
        if gpu is None:
            try:
                import torch
                gpu = bool(torch.cuda.is_available())
            except ImportError:
                gpu = False
        shape = TaskShape(n=len(yc), d_enc=d_encoded(Xc), d_clean=d_clean(Xc), n_classes=K,
                          problem_type=problem_type, gpu=gpu)
        planner = (self.planner_factory or (lambda tl: DeadlinePlanner(tl, members=list(self.members))))(
            self.time_limit)
        order = planner.order(shape)
        tm["prep"] = self.clock() - t
        log: List[dict] = []
        fitted, oofs = [], {}
        for name in tqdm(order, desc="HARFinal members", disable=not self.verbose):
            elapsed = self.clock() - t_start
            ok, rec = planner.admit(name, shape, elapsed)
            rec = dict(member=name, **rec)
            if not ok:
                rec["status"] = "skipped_budget"
                log.append(rec)
                if self.verbose:
                    _log(f"skip {name}: need {rec['need_s']} s > budget {rec['budget_s']} s")
                continue
            t = self.clock()
            try:
                mb = make_member(name, seed)
                oof = mb.fit(Xc, yc, foldid, problem_type, K)
                if not np.isfinite(oof).all():
                    raise FloatingPointError("non-finite OOF")
                sec = self.clock() - t
                planner.record(name, sec, shape)
                oof_metric = metric(problem_type, yc, oof)    # can raise: keep the member out of the stack then
                fitted.append(mb)
                oofs[name] = oof
                rec.update(status="ok", seconds=round(sec, 2), oof_metric=oof_metric, info=getattr(mb, "info_", None))
                if self.verbose:
                    _log(f"{name}: {sec:.1f} s (estimate {rec['estimate_s']} s), OOF {rec['oof_metric']:.5f}")
            except Exception as exc:                      # one failing member must not stop the system
                rec.update(status="error", error=f"{type(exc).__name__}: {str(exc)[:300]}",
                           seconds=round(self.clock() - t, 2))
                if self.verbose:
                    _log(f"{name} failed: {rec['error']}")
                _free_gpu()
            log.append(rec)
            tm[f"member_{name}"] = self.clock() - t
        # ---- stack (columns in plan order)
        t = self.clock()
        self.members_ = fitted
        self.y_range_ = (float(np.min(yc)), float(np.max(yc))) if problem_type == "regression" else None
        if not fitted:
            self.stack_ = self._prior(yc)
            stack_info = dict(kind="prior")
        else:
            self.stack_ = self._fit_stack([oofs[m.name] for m in fitted], yc, foldid)
            stack_info = dict(kind=self.stack_["kind"], weights=_weights(self.stack_),
                              dropped=self.stack_.get("dropped"),
                              oof_metric=metric(problem_type, yc, self._apply(self.stack_, self._Z(
                                  [oofs[m.name] for m in fitted]))))
        tm["stack"] = self.clock() - t
        self.fit_log_ = dict(order=order, members=log, stack=stack_info, shape=dataclasses_asdict(shape),
                             seed=seed, time_limit=self.time_limit, timing={k: round(v, 3) for k, v in tm.items()},
                             fit_seconds=round(self.clock() - t_start, 2),
                             used=[m.name for m in fitted])
        if self.verbose:
            _log(f"fit done: {self.fit_log_['fit_seconds']} s; used {self.fit_log_['used']}; stack {stack_info}")
        _free_gpu()
        return self

    # ------------------------------------------------------------------------------------------- stack
    def _Z(self, cols):
        if self.problem_type == "multiclass":
            return np.stack(cols, 1)
        return np.column_stack(cols)

    def _fit_stack(self, cols, y, foldid):
        Z = self._Z(cols)
        if self.problem_type == "multiclass":
            from halmodel import stack_mk as MK
            st = MK.fit_stack_mk(Z, y.astype(int), foldid=foldid, l2=1e-6)
        else:
            from halmodel import stack_dedup as SD
            st = SD.fit_stack_v14(self.problem_type, Z, y, foldid=foldid)
        return st

    def _apply(self, st, Z):
        if st["kind"] == "prior":
            n = Z.shape[0]
            return np.tile(st["score"], (n, 1)) if np.ndim(st["score"]) else np.full(n, float(st["score"]))
        if st["kind"] == "softmax_mk":
            from halmodel import stack_mk as MK
            return MK.apply_mk(st, Z)
        from halmodel import stack_dedup as SD
        return SD.apply_v14(st, Z)

    def _prior(self, y):
        if self.problem_type == "regression":
            return dict(kind="prior", score=float(np.mean(y)))
        if self.problem_type == "binary":
            p = float(np.clip(np.mean(y), 1e-6, 1 - 1e-6))
            return dict(kind="prior", score=math.log(p / (1 - p)))
        cnt = np.bincount(y.astype(int), minlength=self.n_classes_).astype(float) + 1e-6
        return dict(kind="prior", score=np.log(cnt / cnt.sum()))

    # ------------------------------------------------------------------------------------------- predict
    def decision_function(self, X: pd.DataFrame) -> np.ndarray:
        Xc = clean_columns(X)[self.columns_]
        if self.stack_["kind"] == "prior":
            return self._apply(self.stack_, np.zeros((len(Xc), 1)))
        cols = [m.predict(Xc) for m in self.members_]
        return self._apply(self.stack_, self._Z(cols))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        s = self.decision_function(X)
        if self.problem_type == "regression":
            return np.clip(s, *self.y_range_)            # v14 / v16 regression output clip
        raise ValueError("predict() is for regression; use predict_proba()")

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        s = self.decision_function(X)
        if self.problem_type == "binary":
            p1 = 1.0 / (1.0 + np.exp(-s))
            return np.column_stack([1.0 - p1, p1])
        e = s - s.max(1, keepdims=True)
        p = np.exp(e)
        return p / p.sum(1, keepdims=True)


def _weights(st):
    if st["kind"] == "softmax_mk":
        return dict(A=np.round(np.asarray(st["A"], float), 6).tolist(), b=np.round(np.asarray(st["b"]), 6).tolist())
    out = dict(w=np.round(np.asarray(st["w"], float), 6).tolist())
    if "b0" in st:
        out["b0"] = round(float(st["b0"]), 6)
    return out


def dataclasses_asdict(x):
    import dataclasses
    return dataclasses.asdict(x)


def _free_gpu():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass

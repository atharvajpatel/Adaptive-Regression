"""Plain-word rules, functional-ANOVA components and variable importance for a fitted HAL."""
import numpy as np
import pandas as pd


def fmt(v):
    """Short number text: thousands separators for big values, 4 significant digits else."""
    v = float(v)
    if v == 0.0:
        return "0"
    if abs(v) >= 1000:
        return f"{v:,.0f}"
    return f"{v:.4g}"


def term_parts(prep, key, s):
    """For each factor (j, u) of a key: (feature name, original variable, threshold in original units)."""
    out = []
    for j, u in key:
        f = prep.features_[j]
        thr = float(u) if s == 0 else float(prep.lo_[j] + u * prep.sc_[j])
        out.append((f, thr))
    return out


def _factor_text(f, thr, s):
    binary = f.kind in ("onehot", "missing")
    if s == 0:
        if binary:
            return f.name if f.kind == "onehot" else f"{f.var} is missing"
        return f"{f.name} >= {fmt(thr)}"
    if binary:                                   # knot 0 on a 0/1 column: the hinge is the indicator
        return f"[{f.name}]" if f.kind == "onehot" else f"[{f.var} is missing]"
    pw = "" if s == 1 else "^2"
    if thr == 0.0:
        return f"({f.name})_+{pw}"
    sign = "-" if thr > 0 else "+"
    return f"({f.name} {sign} {fmt(abs(thr))})_+{pw}"


def rules_table(model):
    """One row per nonzero term, sorted by contribution. The first row is the intercept."""
    prep, s = model.prep_, model.smoothness
    H = model.basis_.columns(model._Xb_train, model.keys_)
    rows = [dict(term="(intercept)", variables=(), thresholds=(), smoothness=s, coefficient=model.intercept_,
                 support_share=1.0, contribution=abs(model.intercept_), coef_basis=model.intercept_, key=())]
    for i, (key, b) in enumerate(zip(model.keys_, model.coef_)):
        parts = term_parts(prep, key, s)
        coef = float(b)
        if s >= 1:
            for (f, _), (j, _) in zip(parts, key):
                if f.kind not in ("onehot", "missing"):
                    coef /= prep.sc_[j] ** s
        texts = [_factor_text(f, thr, s) for f, thr in parts]
        if s == 0:
            term = " AND ".join(texts) + f"  ->  {coef:+.4g}"
        else:
            unit = ""
            if len(parts) == 1 and parts[0][0].kind not in ("onehot", "missing") and s == 1:
                unit = f" per unit of {parts[0][0].name}"
            term = f"{coef:+.4g} x " + " x ".join(texts) + unit
        h = H[:, i]
        rows.append(dict(term=term, variables=tuple(f.name for f, _ in parts),
                         thresholds=tuple(thr for _, thr in parts), smoothness=s, coefficient=coef,
                         support_share=float(np.mean(h != 0.0)), contribution=float(np.mean(np.abs(b * h))),
                         coef_basis=coef if s == 0 else float(b), key=key))
    df = pd.DataFrame(rows)
    body = df.iloc[1:].sort_values("contribution", ascending=False, kind="stable")
    return pd.concat([df.iloc[:1], body], ignore_index=True)


def eval_rules_by_hand(rules, Zorig, names):
    """Evaluate a rules table on Z in original units (training range, clipped) with plain numpy.

    This uses only the table: variables, thresholds, smoothness and coefficient.
    """
    col = {n: i for i, n in enumerate(names)}
    out = np.zeros(Zorig.shape[0])
    for _, r in rules.iterrows():
        if not r["variables"]:
            out += r["coefficient"]
            continue
        h = np.ones(Zorig.shape[0])
        for v, t in zip(r["variables"], r["thresholds"]):
            x = Zorig[:, col[v]]
            if r["smoothness"] == 0:
                h *= (x >= t)
            else:
                h *= np.maximum(x - t, 0.0) ** r["smoothness"]
        out += r["coefficient"] * h
    return out


def components(model, X):
    """Functional-ANOVA split of the decision function: one array per set of ORIGINAL variables.

    The arrays sum exactly to decision_function(X) - intercept_.
    """
    Xb = model._basis_input(model.prep_.transform(X))
    H = model.basis_.columns(Xb, model.keys_)
    vars_ = model.prep_.vars_
    out = {}
    for i, (key, b) in enumerate(zip(model.keys_, model.coef_)):
        S = tuple(sorted({str(vars_[j]) for j, _ in key}))
        out.setdefault(S, np.zeros(Xb.shape[0]))
        out[S] = out[S] + b * H[:, i]
    return out


def variable_importance(comp):
    """Mean |component| per original variable. An interaction is shared equally by its variables."""
    imp = {}
    for S, v in comp.items():
        a = float(np.mean(np.abs(v)))
        for x in S:
            imp[x] = imp.get(x, 0.0) + a / len(S)
    return pd.Series(imp, dtype=float).sort_values(ascending=False)

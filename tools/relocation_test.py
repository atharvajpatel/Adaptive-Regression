"""Relocation test: copy fitted work dirs to a different root at a deep path; load and predict there.

    python -P relocation_test.py <fixtures_dir> <dest_root> <out.json> [fixture ...]

Per fixture, in a fresh child process (GPU needed):
  P0 = frozen predictor on the ORIGINAL work dir, full X_pred (the reference; nothing else loaded yet).
  Copies (only the predict files: final.json, schema.json, rules.pkl, har/runs/<run>/{state.json, members/*}) to
    <dest_root>/<deep path>/win_fit/work    : final.json as written by the fit (Windows separators here)
    <dest_root>/<deep path>/linux_fit/work  : final.json with har_root in "/" form, exactly what a Linux fit writes
                                              (engine.finalize: os.path.relpath; member paths are "/" already)
  Directions (each: frozen and fast predictor, full X_pred, compared with P0 bit for bit):
    win->win      load win_fit on this machine (Windows)
    win->linux    load win_fit through portable_work_dir(sep="/") (the POSIX rules; real Linux: Modal run)
    linux->win    load linux_fit on this machine
    linux->linux  load linux_fit through portable_work_dir(sep="/") (no view needed; real Linux: Modal run)
  An audit hook records every file opened during the relocated loads and predicts: none may be under the
  original fixture folder. The absolute fit-time paths stored in state.json (params.global_file) point to temp
  folders that no longer exist; the loads succeed without them.
On Linux the same script runs the two "->linux" directions natively (sep is the native one there).
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

# Depth 8 (the default) gives member paths up to 260 characters under C:\Users\Public: one over the Windows
# MAX_PATH limit (259) when LongPathsEnabled is 0. HAR_RELOC_DEPTH sets a smaller depth.
DEEP = Path(*[f"lvl{i:02d}_relocated" for i in range(int(os.environ.get("HAR_RELOC_DEPTH", "8")))])


def copy_predict_files(src_work: Path, dst_work: Path):
    for f in ("final.json", "schema.json", "rules.pkl"):
        if (src_work / f).exists():
            dst_work.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src_work / f, dst_work / f)
    for run in (src_work / "har" / "runs").iterdir():
        d = dst_work / "har" / "runs" / run.name
        (d / "members").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(run / "state.json", d / "state.json")
        for m in (run / "members").iterdir():
            if m.is_file():
                shutil.copyfile(m, d / "members" / m.name)


def child(fx_dir, dest):
    import numpy as np
    import pandas as pd

    import adaptive_regressor as A

    fx = Path(fx_dir)
    X = pd.read_parquet(fx / "X_pred.parquet")
    X.columns = [str(c) for c in X.columns]
    out = {}
    p0 = np.asarray(A.load_predictor(str(fx / "work"), "frozen").predict(X), float)
    base = Path(dest) / DEEP / fx.name
    if base.exists():
        shutil.rmtree(base)
    win, lin = base / "win_fit" / "work", base / "linux_fit" / "work"
    copy_predict_files(fx / "work", win)
    copy_predict_files(fx / "work", lin)
    fj = json.loads((lin / "final.json").read_text())
    if isinstance(fj.get("har_root"), str):
        fj["har_root"] = fj["har_root"].replace("\\", "/")
    (lin / "final.json").write_text(json.dumps(fj))
    out["har_root_win"] = json.loads((win / "final.json").read_text()).get("har_root")
    out["har_root_linux"] = fj.get("har_root")
    out["path_len"] = len(str(win / "har" / "runs" / "x" / "members" / "E4_4096.pkl"))
    st_files = list((fx / "work" / "har" / "runs").glob("*/state.json"))
    gf = set()
    for s in st_files:
        for r in json.loads(s.read_text()).get("records", []):
            g = (r.get("params") or {}).get("global_file")
            if g:
                gf.add(g)
    out["stored_global_files"] = len(gf)
    out["stored_global_files_exist"] = sum(os.path.exists(g) for g in gf)

    opened = []
    orig = str(fx.resolve()).lower()

    def hook(ev, args):
        if ev == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
            p = os.fsdecode(args[0])
            if p.lower().startswith(orig):
                opened.append(p)

    sys.addaudithook(hook)
    cases = {}
    plan = [("win->win", win, None), ("win->linux", win, "/"), ("linux->win", lin, None), ("linux->linux", lin, "/")]
    for pred in ("frozen", "fast"):  # frozen first: the fast predictor patches the halgpu kernel loader
        for name, work, sep in plan:
            d, view = A.portable_work_dir(str(work), sep=sep)
            try:
                p = A._load(d, pred, None)
                y = np.asarray(p.predict(X), float)
                del p
            finally:
                if view:
                    shutil.rmtree(view, ignore_errors=True)
            cases[f"{name}:{pred}"] = dict(view=view is not None, bitwise=bool(y.tobytes() == p0.tobytes()),
                                           max_abs=float(np.abs(y - p0).max()))
    out["cases"] = cases
    out["opened_under_original"] = opened[:5]
    out["pass"] = all(c["bitwise"] for c in cases.values()) and not opened
    shutil.rmtree(base, ignore_errors=True)
    print(json.dumps(out))


def main(fx_root, dest, out_path, names):
    fx_root = Path(fx_root)
    names = names or sorted(p.name for p in fx_root.iterdir() if (p / "fixture.json").exists())
    res, ok = {}, True
    for n in names:
        cp = subprocess.run([sys.executable, "-P", __file__, "--child", str(fx_root / n), dest],  # noqa: S603
                            capture_output=True, text=True)
        last = [ln for ln in cp.stdout.splitlines() if ln.startswith("{")]
        res[n] = json.loads(last[-1]) if last else {"pass": False, "crash": cp.stderr[-2000:]}
        ok &= res[n]["pass"]
        print(n, "PASS" if res[n]["pass"] else "FAIL",
              {k: v["bitwise"] for k, v in res[n].get("cases", {}).items()}, flush=True)
    Path(out_path).write_text(json.dumps(dict(all_pass=bool(ok), dest=dest, fixtures=res), indent=1))
    print("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    if sys.argv[1] == "--child":
        child(sys.argv[2], sys.argv[3])
    else:
        sys.exit(main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]))

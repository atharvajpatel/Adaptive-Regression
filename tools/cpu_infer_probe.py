"""Probe: can a GPU-fitted model predict on a CPU-only machine with the package today? (report only)

    python -P cpu_infer_probe.py <fixtures_dir> <out.json> [fixture ...]

Each fixture runs in a child process with CUDA hidden (CUDA_VISIBLE_DEVICES="-1"; on Windows "" did not hide it), so torch sees no GPU.
Stage A: the package as shipped (load_predictor "frozen" and "fast"). Expect a failure; record it.
Stage B (experiment, not a package feature): unpickle with CUDA storages mapped to CPU
(torch.storage._load_from_bytes -> torch.load(map_location="cpu")), and HAL_TORCH_KERNELS=1 (the plain-torch
kernel path of har_nys_port), then predict and compare with the GPU reference ref_pred.npy.
"""

import json
import os
import subprocess
import sys
import traceback
from pathlib import Path


def child(fx_dir, stage):
    import numpy as np
    import pandas as pd

    out = {"stage": stage}
    import torch

    out["cuda_available"] = bool(torch.cuda.is_available())
    import adaptive_regressor as A

    d = Path(fx_dir)
    X = pd.read_parquet(d / "X_pred.parquet")
    X.columns = [str(c) for c in X.columns]
    ref = np.load(d / "ref_pred.npy")
    if stage == "B":
        import io

        import torch.storage as TS

        def _cpu_load(b):
            return torch.load(io.BytesIO(b), map_location="cpu", weights_only=False)

        TS._load_from_bytes = _cpu_load
        os.environ["HAL_TORCH_KERNELS"] = "1"
    for pred in ("frozen",) if stage == "B" else ("frozen", "fast"):
        r = {}
        try:
            p = A.load_predictor(str(d / "work"), pred)
            r["load"] = "ok"
            y = np.asarray(p.predict(X), float)
            a = np.abs(y - ref)
            r.update(predict="ok", finite=bool(np.isfinite(y).all()), max_abs=float(a.max()),
                     max_rel=float((a / np.maximum(np.abs(ref), 1e-300)).max()), bitwise=bool(np.array_equal(y, ref)))
        except Exception as e:  # noqa: BLE001
            tb = traceback.format_exc().strip().splitlines()
            r["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            r["where"] = [ln.strip() for ln in tb if ln.strip().startswith("File")][-3:]
        out[pred] = r
    print(json.dumps(out))


def main(fx_root, out_path, names):
    fx_root = Path(fx_root)
    names = names or sorted(p.name for p in fx_root.iterdir() if (p / "fixture.json").exists())
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")  # "" does not hide the GPU on Windows torch; "-1" does
    res = {}
    for n in names:
        res[n] = {}
        for stage in ("A", "B"):
            cp = subprocess.run([sys.executable, "-P", __file__, "--child", str(fx_root / n), stage],
                                env=env, capture_output=True, text=True, timeout=1800, check=False)
            last = [ln for ln in cp.stdout.splitlines() if ln.startswith("{")]
            res[n][stage] = json.loads(last[-1]) if last else {"crash": cp.stderr[-1500:]}
            print(n, stage, json.dumps(res[n][stage])[:600], flush=True)
    Path(out_path).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "--child":
        child(sys.argv[2], sys.argv[3])
    else:
        main(sys.argv[1], sys.argv[2], sys.argv[3:])

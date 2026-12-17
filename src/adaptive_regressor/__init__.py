"""adaptive-regressor: the engine of Adaptive Regression (AR), TabArena entries AR_StandardR and AR_Fast.

Inside the engine, the names ``har``, ``har35`` and ``HAR35Predictor`` refer to Highly Adaptive Ridge (HAR), the kernel
component of the method. They are part of the benchmarked code and of the fitted files, so they stay as they are.

The engine code is in ``_frozen/``. It is a byte-for-byte copy of the code that the frozen fit and predict paths
execute (found with a module trace of real fits); only listed path edits differ. The folder mirrors the original
project layout, because the engine finds its cost tables and helper packages from its own file location.

Public helpers:

* ``AR_ROOT`` -- the engine root (``cfg["har_root"]`` of a fit).
* ``ENGINE_FILE`` -- the engine script. A fit runs it as ``python -u ENGINE_FILE fit <work_dir>`` in the SAME
  interpreter (``sys.executable``); the engine starts its own child processes from there.
* ``load_predictor(work_dir, predictor=None)`` -- the inductive predictor of a finished work dir, in this
  process. ``predictor="fast"`` (default) = ``FastHAR35Predictor`` (freeze addendum A1: exact numeric kernels in
  ``_fast/``, same predictions bit for bit on the same batch); ``predictor="frozen"`` = the frozen
  ``HAR35Predictor``. The env var ``AR_PREDICTOR`` sets the default.
* ``check_install()`` -- sha256 check of every engine file; raises on a missing or changed file.

Cubin cache (fast predictor): NVRTC CUBIN files are cached on disk, keyed by sha256 of torch / CUDA / compute
capability / NVRTC version / flags / kernel source. Directory: ``AR_CUBIN_CACHE`` if set, else the user cache
folder (``$XDG_CACHE_HOME`` or ``~/.cache`` on Linux, ``%LOCALAPPDATA%`` on Windows) ``/adaptive_regressor/cubin``,
else a folder in the temp dir. When no folder is writable the cache is off (compile in memory, as frozen).

VRAM: ``persist_kernels`` (on by default) keeps the knot-side state of each fast s0 kernel on the GPU between
calls: up to about 134 MB per s0w member (knot masks / bit planes, power table). It is freed with the predictor.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

__version__ = "0.1.1"

_FROZEN = Path(__file__).resolve().parent / "_frozen"
AR_ROOT = _FROZEN / "core"
ENGINE_HOME = AR_ROOT / "integration" / "tabarena_har35"
ENGINE_FILE = ENGINE_HOME / "har35" / "engine.py"
FAST_HOME = Path(__file__).resolve().parent / "_fast"
PREDICTORS = ("fast", "frozen")


def _cache_errors(rel, path, shipped):
    """Check a writable cache file of the frozen engine (``cache_files`` in MANIFEST.json).

    The engine adds one key per new host to ``core/runs/logs/r28/A/hostbench.json`` (a GEMM microbench at the
    first fit on that host). New keys are allowed. Every shipped key must still be there with the same value.
    """
    import hashlib
    import json

    try:
        cur = json.loads(path.read_text())
    except ValueError:
        return [f"cache file does not parse: {rel}"]
    out = []
    for k, digest in shipped.items():
        if k not in cur:
            out.append(f"cache key missing: {rel}: {k}")
        elif hashlib.sha256(json.dumps(cur[k], sort_keys=True).encode()).hexdigest() != digest:
            out.append(f"cache key changed: {rel}: {k}")
    return out


def check_install() -> int:
    """Check that every engine file of ``_frozen/MANIFEST.json`` exists with its sha256. Return the file count.

    The frozen engine catches member failures and falls back (a member drops out of the stack; with no member,
    the stack is the training mean). A missing module or data file would therefore give a weaker model without
    an error. This check makes an incomplete install fail loudly before any fit work.
    """
    import hashlib
    import json

    man = json.loads((_FROZEN / "MANIFEST.json").read_text())
    caches = man.get("cache_files", {})
    bad = []
    for rel, digest in man["files"].items():
        p = _FROZEN / rel
        if not p.is_file():
            bad.append(f"missing: {rel}")
        elif rel in caches:
            bad += _cache_errors(rel, p, caches[rel])
        elif hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            bad.append(f"sha256 mismatch: {rel}")
    for rel, digest in man.get("fast_files", {}).items():
        p = _FROZEN.parent / rel
        if not p.is_file():
            bad.append(f"missing: {rel}")
        elif hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            bad.append(f"sha256 mismatch: {rel}")
    if bad:
        msg = f"adaptive-regressor install is incomplete or changed ({len(bad)} files): " + "; ".join(bad[:20])
        raise RuntimeError(msg)
    return len(man["files"]) + len(man.get("fast_files", {}))


# Exceptions in the engine logs that mean a broken install (a module or data file is missing), not a fit problem.
INSTALL_ERROR_MARKERS = ("ModuleNotFoundError", "No module named", "ImportError", "FileNotFoundError")


def install_errors(work_dir: str) -> list[str]:
    """Return the engine log lines of ``work_dir`` that show a missing module or file (empty list: none)."""
    hits = []
    for p in sorted(Path(work_dir).rglob("*.log")):
        for line in p.read_text(errors="replace").splitlines():
            if any(m in line for m in INSTALL_ERROR_MARKERS):
                hits.append(f"{p.name}: {line.strip()[:300]}")
    return hits


def _writable(d: Path) -> bool:
    try:
        d.mkdir(parents=True, exist_ok=True)
        t = d / f".probe{os.getpid()}"
        t.write_bytes(b"")
        t.unlink()
        return True
    except OSError:
        return False


def cubin_cache_dir() -> str | None:
    """The writable cubin cache folder (see the module docstring), or None (cache off)."""
    import tempfile

    env = os.environ.get("AR_CUBIN_CACHE")
    if env:
        return env if _writable(Path(env)) else None
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    for d in (base / "adaptive_regressor" / "cubin", Path(tempfile.gettempdir()) / "adaptive_regressor_cubin"):
        if _writable(d):
            return str(d)
    return None


def portable_work_dir(work_dir: str, sep: str | None = None) -> tuple[str, str | None]:
    """Return ``(dir, view)``: the work dir the frozen predictor can read on this OS.

    ``final.json`` stores ``har_root`` with the separator of the OS that ran the fit
    (``os.path.relpath`` in the frozen engine): ``har\runs\fit_s0_ref_fast`` after a Windows fit. Windows
    accepts ``/`` and ``\\``, but POSIX treats ``\\`` as a name character, so a Windows-fitted work dir does not
    load on Linux. The member paths in ``state.json`` are always written with ``/`` and are portable.

    When ``har_root`` holds a separator this OS does not accept (``\\`` on POSIX), this function writes a view
    folder: a copy of ``final.json`` whose ``har_root`` is the absolute native path of the same folder, plus
    byte copies of ``schema.json`` and ``rules.pkl``. The frozen predictor then reads the view (it joins the
    absolute ``har_root`` to the view folder, which gives the absolute path). The fitted files are not changed and
    no frozen byte changes. The caller removes ``view`` after the load (``load_predictor`` does). ``sep`` is for
    tests (``"/"`` = POSIX rules); default ``os.sep``.
    """
    import json
    import shutil
    import tempfile

    sep = sep or os.sep
    work = Path(work_dir)
    final = json.loads((work / "final.json").read_text())
    hr = final.get("har_root")
    if final.get("kind") == "prior" or not isinstance(hr, str) or not (sep == "/" and "\\" in hr):
        return str(work), None
    parts = [x for x in hr.replace("\\", "/").split("/") if x]
    root = work.joinpath(*parts).resolve()
    if not (root / "state.json").is_file():
        return str(work), None  # leave the error to the frozen loader
    view = tempfile.mkdtemp(prefix="har_view_")
    final["har_root"] = str(root)
    (Path(view) / "final.json").write_text(json.dumps(final))
    for name in ("schema.json", "rules.pkl"):
        if (work / name).is_file():
            shutil.copyfile(work / name, Path(view) / name)
    return view, view


def load_predictor(work_dir: str, predictor: str | None = None, opts: dict | None = None):
    """Return the predictor of a finished work dir, loaded in this process.

    ``predictor``: ``"fast"`` (default; ``FastHAR35Predictor`` with its default options) or ``"frozen"``
    (``HAR35Predictor``). Both give the same predictions bit for bit on the same batch.
    The member files hold CUDA tensors when the fit used a GPU, so a GPU fit needs a CUDA device here too.
    The engine root goes on ``sys.path`` (the member pickles name the engine modules).
    """
    predictor = predictor or os.environ.get("AR_PREDICTOR", "fast")
    if predictor not in PREDICTORS:
        msg = f"adaptive-regressor: predictor must be one of {PREDICTORS}, not {predictor!r}"
        raise ValueError(msg)
    import shutil

    work, view = portable_work_dir(work_dir)
    try:
        return _load(work, predictor, opts)
    finally:
        if view:
            shutil.rmtree(view, ignore_errors=True)


def _load(work_dir: str, predictor: str, opts: dict | None):
    if str(ENGINE_HOME) not in sys.path:
        sys.path.insert(0, str(ENGINE_HOME))
    if predictor == "frozen":
        from har35.engine import HAR35Predictor

        return HAR35Predictor(str(work_dir), str(AR_ROOT))
    o = dict(opts or {})
    cache = cubin_cache_dir()
    if cache is None:
        o["cubin_cache"] = False
    elif "fastkern" not in sys.modules:
        # The engine module fastkern reads the folder once, at import, from its own variable HAR_CUBIN_CACHE.
        os.environ["HAR_CUBIN_CACHE"] = cache
    if str(FAST_HOME) not in sys.path:
        sys.path.insert(0, str(FAST_HOME))
    from fastpred import FastHAR35Predictor

    return FastHAR35Predictor(str(work_dir), str(AR_ROOT), o)


__all__ = [
    "AR_ROOT",
    "ENGINE_FILE",
    "ENGINE_HOME",
    "FAST_HOME",
    "INSTALL_ERROR_MARKERS",
    "PREDICTORS",
    "__version__",
    "check_install",
    "cubin_cache_dir",
    "install_errors",
    "load_predictor",
    "portable_work_dir",
]

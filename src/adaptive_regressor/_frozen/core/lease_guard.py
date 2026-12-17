"""Helpers for jobs that run under a lease (ClaudeCommand/cluster/lease.ps1).

lease.ps1 puts this folder on PYTHONPATH, so a leased job can `import lease_guard`.

Typical training loop:

    import lease_guard as lg
    lg.setup_torch()                                   # obey the leased threads and VRAM
    loader = DataLoader(ds, batch_size=64, **lg.loader_kwargs())
    guard = lg.ThermalGuard(save_fn=save_checkpoint, checkpoint_minutes=20)
    for batch in loader:
        train_step(batch)
        guard.step()                                   # hold-steady idle, pause, stop, periodic checkpoint

Fast I/O ("make this fast"): parallel_map, copy_tree, read_files use all leased threads.
"""
import json
import os
import shutil
import signal
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CLUSTER_DIR = Path(__file__).resolve().parent
THERMAL_FILE = CLUSTER_DIR / "thermal.json"
GPU_VRAM_GB = 12.0


# ---------- lease values ----------

def threads() -> int:
    """Leased thread count (1 if not under a lease)."""
    return max(1, int(os.environ.get("LEASE_THREADS", "1")))


def vram_gb() -> float:
    return float(os.environ.get("LEASE_VRAM_GB", "0"))


def ram_gb() -> float:
    return float(os.environ.get("LEASE_RAM_GB", "0"))


def setup_torch():
    """Set torch threads to the lease, and cap this process's VRAM to the leased amount."""
    import torch

    torch.set_num_threads(threads())
    torch.set_num_interop_threads(max(1, min(4, threads() // 2)))
    if vram_gb() > 0 and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(min(1.0, vram_gb() / GPU_VRAM_GB))
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True


def loader_kwargs(gpu: bool = True) -> dict:
    """Fast DataLoader settings inside the lease: one thread stays with the main process."""
    workers = max(0, threads() - 1)
    kw = {"num_workers": workers, "pin_memory": gpu and vram_gb() > 0}
    if workers > 0:
        kw.update(persistent_workers=True, prefetch_factor=4)
    return kw


# ---------- fast parallel I/O ----------

def parallel_map(fn, items, workers: int | None = None):
    """Run fn over items with the leased threads (good for I/O: reads, decodes, copies, downloads)."""
    with ThreadPoolExecutor(max_workers=workers or threads()) as ex:
        return list(ex.map(fn, items))


def copy_tree(src, dst, workers: int | None = None, move: bool = False):
    """Copy (or move) a folder tree in parallel. Returns the number of files."""
    src, dst = Path(src), Path(dst)
    files = [p for p in src.rglob("*") if p.is_file()]
    for d in {dst / p.relative_to(src).parent for p in files}:
        d.mkdir(parents=True, exist_ok=True)
    op = shutil.move if move else shutil.copy2
    parallel_map(lambda p: op(str(p), str(dst / p.relative_to(src))), files, workers)
    if move:
        shutil.rmtree(src, ignore_errors=True)
    return len(files)


def read_files(paths, loader=lambda p: Path(p).read_bytes(), workers: int | None = None):
    """Load many files in parallel with any loader (np.load, PIL.Image.open, json.load, ...)."""
    return parallel_map(loader, list(paths), workers)


# ---------- thermal guard ----------

def overridden() -> bool:
    """True when the user explicitly overrode the cooling / battery rules for this lease."""
    return os.environ.get("LEASE_OVERRIDE") == "1"


def thermal_state() -> dict:
    """Current monitor state. Returns {'state': 'ok', 'idle_fraction': 0} if no monitor runs or the lease is overridden."""
    if overridden():
        return {"state": "ok", "idle_fraction": 0.0}
    try:
        return json.loads(THERMAL_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"state": "ok", "idle_fraction": 0.0}


class ThermalGuard:
    """Call step() once per training step (or batch of work).

    - ok:    sleeps idle_fraction of the time (hold steady near the setpoint, no big hot/cool swings).
    - pause: saves a checkpoint, then waits until the monitor says ok.
    - stop:  saves a checkpoint and exits with code 3.
    Also saves a checkpoint every checkpoint_minutes, and on Ctrl+C / termination.
    """

    def __init__(self, save_fn=None, checkpoint_minutes: float = 20, poll_seconds: float = 2.0, verbose: bool = True):
        self.save_fn = save_fn
        self.ckpt_every = checkpoint_minutes * 60
        self.poll = poll_seconds
        self.verbose = verbose
        self._last_ckpt = time.monotonic()
        self._last_poll = 0.0
        self._last_step = time.monotonic()
        self._state = {"state": "ok", "idle_fraction": 0.0}
        self.idle_seconds = 0.0
        for sig in (signal.SIGINT, signal.SIGTERM, getattr(signal, "SIGBREAK", None)):
            if sig is not None:
                signal.signal(sig, self._on_signal)

    def _say(self, msg):
        if self.verbose:
            print(f"[lease_guard] {msg}", flush=True)

    def save(self, why: str):
        if self.save_fn:
            self._say(f"checkpoint ({why})")
            self.save_fn()
        self._last_ckpt = time.monotonic()

    def _on_signal(self, signum, frame):
        self.save(f"signal {signum}")
        sys.exit(130)

    def _refresh(self, force=False):
        now = time.monotonic()
        if force or now - self._last_poll >= self.poll:
            self._state = thermal_state()
            self._last_poll = now
        return self._state

    def step(self):
        now = time.monotonic()
        step_time = now - self._last_step
        st = self._refresh()

        if st.get("state") == "stop":
            self.save("thermal hard stop")
            self._say(f"STOP: {st.get('reason')}")
            sys.exit(3)

        if st.get("state") == "pause":
            self.save("thermal pause")
            self._say(f"PAUSE: {st.get('reason')}")
            t0 = time.monotonic()
            while True:
                time.sleep(5)
                st = self._refresh(force=True)
                if st.get("state") == "stop":
                    self._say(f"STOP: {st.get('reason')}")
                    sys.exit(3)
                if st.get("state") == "ok":
                    break
            self.idle_seconds += time.monotonic() - t0
            self._say(f"RESUME: {st.get('reason')}")
        else:
            idle = float(st.get("idle_fraction", 0) or 0)
            if idle > 0 and step_time > 0:
                # Idle so that idle / (work + idle) == idle_fraction.
                nap = min(30.0, step_time * idle / (1 - idle))
                time.sleep(nap)
                self.idle_seconds += nap

        if self.ckpt_every and time.monotonic() - self._last_ckpt >= self.ckpt_every:
            self.save("periodic")
        self._last_step = time.monotonic()

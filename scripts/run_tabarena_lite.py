"""Run Adaptive Regression (AR) on the 13 regression tasks of TabArena-Lite with the official TabArena pipeline.

    python -P scripts/run_tabarena_lite.py --out output/lite                   # both entries
    python -P scripts/run_tabarena_lite.py --out output/lite --entries AR_Fast

Needs one CUDA GPU and a TabArena install that holds the AR system (``tabarena/systems/adaptive_regression``). The defaults are
the resources of the reported run: 3 600 s, 8 CPU threads, 1 GPU and 12 GB of RAM per fit. A second start skips the
finished jobs. Both entries took 3.2 h of fit time on an RTX 5070 Laptop GPU.
"""

from __future__ import annotations

import argparse
from pathlib import Path

ENTRIES = ("AR_StandardR", "AR_Fast")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="folder for the results cache and the leaderboard")
    ap.add_argument("--entries", nargs="+", choices=ENTRIES, default=list(ENTRIES))
    ap.add_argument("--time-limit", type=int, default=3600)
    ap.add_argument("--num-cpus", type=int, default=8)
    ap.add_argument("--memory-limit", type=float, default=12)
    ap.add_argument("--dry-run", action="store_true", help="print the jobs, fit nothing")
    a = ap.parse_args()

    from tabarena.contexts import TabArenaContext
    from tabarena.legacy.benchmark.experiment import TabArenaV0pt1ExperimentBundle
    from tabarena.systems import get_system_registry

    registry = get_system_registry()
    experiments = TabArenaV0pt1ExperimentBundle(
        models=[(registry[name].config_generator, 0) for name in a.entries], system_experiments=True
    ).build_experiments(
        time_limit=a.time_limit, num_cpus=a.num_cpus, num_gpus=1, memory_limit=a.memory_limit
    )
    context = TabArenaContext()
    jobs = context.build_jobs(experiments, subset="lite", problem_types=["regression"])
    for job in jobs:
        print(job.experiment.name, job.task.dataset, f"r{job.task.repeat}f{job.task.fold}")
    if a.dry_run:
        return
    context.run_jobs(jobs, expname=str(a.out / "data"), debug_mode=True)


if __name__ == "__main__":
    main()

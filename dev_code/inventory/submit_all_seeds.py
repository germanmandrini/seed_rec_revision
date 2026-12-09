"""Submit seeds 1-20 for every CPU tuning study that does not have them yet.

Each study's best tuning iteration is refitted by models_revised/refit_seeds.py, which
writes results/seeds/<study>/seed_<s>.parquet and skips seeds already on disk. Studies
are packed into array tasks by their tuning run time; long ones are split into seed
blocks. Run again after the array has ended to submit only what is still missing.

Task lists: results/jobs/seeds_<stamp>/task_<k>.txt (study,seeds per line).

Usage: python dev_code/inventory/submit_all_seeds.py [--submit]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "models_revised"))
import common as C  # noqa: E402
import models as M  # noqa: E402

SEEDS = range(1, 21)
BLOCK_HOURS = 1.5  # largest unit of one study
TASK_HOURS = 2.0  # packing target; the standby limit is 4 h
LOAD_HOURS = 0.02  # data and folds, once per unit


def units() -> list:
    """(hours, study, seeds) still missing."""
    out = []
    pattern = os.path.join(C.RESULTS, "tuning*", "**", "tuning_iterations.parquet")
    for f in sorted(glob.glob(pattern, recursive=True)):
        d = os.path.dirname(f)
        with open(os.path.join(d, "run_info.json")) as fh:
            info = json.load(fh)
        if info["family"] in M.GPU_FAMILIES or info["smoke"]:
            continue
        rel = os.path.relpath(d, C.RESULTS)
        seed_dir = os.path.join(C.RESULTS, "seeds", rel)
        missing = [
            s
            for s in SEEDS
            if not os.path.exists(os.path.join(seed_dir, f"seed_{s}.parquet"))
        ]
        if not missing:
            continue
        it = pd.read_parquet(f).sort_values(
            ["val_yield", "iteration"], ascending=[False, True]
        )
        per_seed = float(it.iloc[0]["wall_s"]) / 3600
        size = max(1, int(BLOCK_HOURS / per_seed)) if per_seed else len(missing)
        for i in range(0, len(missing), size):
            block = missing[i : i + size]
            out.append((LOAD_HOURS + per_seed * len(block), rel, block))
    return out


def pack(todo: list) -> list:
    """First-fit decreasing."""
    tasks = []
    for unit in sorted(todo, key=lambda u: -u[0]):
        for task in tasks:
            if task[0] + unit[0] <= TASK_HOURS:
                task[0] += unit[0]
                task[1].append(unit)
                break
        else:
            tasks.append([unit[0], [unit]])
    return tasks


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--submit", action="store_true", help="otherwise only count")
    args = ap.parse_args()
    todo = units()
    tasks = pack(todo)
    print(
        f"{len({u[1] for u in todo})} studies, {sum(len(u[2]) for u in todo)} seeds "
        f"missing: {len(tasks)} tasks, ~{sum(t[0] for t in tasks):.0f} job-hours"
    )
    if not args.submit or not tasks:
        return
    folder = os.path.abspath(
        os.path.join(C.RESULTS, "jobs", "seeds_" + time.strftime("%Y%m%d_%H%M%S"))
    )
    os.makedirs(folder)
    for k, (_, group) in enumerate(tasks):
        with open(os.path.join(folder, f"task_{k}.txt"), "x") as fh:
            for _, rel, block in group:
                fh.write(f"{rel},{' '.join(map(str, block))}\n")
    print(folder)
    script = os.path.join("dev_code", "inventory", "seeds_all.sbatch")
    cmd = f"sbatch --parsable --array=0-{len(tasks) - 1} --export=ALL,FOLDER={folder}"
    sys.stdout.flush()
    assert os.system(f"{cmd} {script}") == 0


if __name__ == "__main__":
    main()

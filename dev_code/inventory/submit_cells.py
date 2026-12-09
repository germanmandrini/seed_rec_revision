"""Submit every missing family x timing x numeric x categorical x target study.

Pools:
  gpu  FT-Transformer and TabNet (both timings), LSTM-weather (in-season)
  cpu  the seven learning-to-rank objectives that were run on one cell per timing
Cells already run (any stage folder, without a training variant) are skipped, as are
cells listed in a queued job. A cell is submitted at most MAX_ATTEMPTS times. Safe to
run again at any time. GPU jobs call this script when they start, to refill the queue.

Job lists and the manifest: results/jobs/. Studies: results/tuning_factorial/.

Usage: python dev_code/inventory/submit_cells.py --pool gpu|cpu [--submit]
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "models_revised"))
import common as C  # noqa: E402

JOBS = os.path.join(C.RESULTS, "jobs")
MANIFEST = os.path.join(JOBS, "manifest.jsonl")
TIMINGS = ("preseason", "inseason")
MAX_ATTEMPTS = 3
GPU_SLOTS = 8  # smallgpu: submitted jobs per user
JOB_HOURS = {"gpu": 10.5, "cpu": 2.5}  # packing target; limits are 12 h and 4 h
# hours per study (pre-season, in-season), from the studies already run
HOURS = {
    "FT-Transformer": (0.45, 2.0),
    "TabNet": (4.8, 5.1),
    "LSTM-weather": (None, 0.15),
    "LightGBM-LambdaRank": (0.29, 0.49),
    "XGBoost-NDCG": (0.24, 0.31),
    "LightGBM-LambdaRank-NDCG3": (0.46, 0.86),
    "XGBoost-NDCG3": (0.23, 0.19),
    "CatBoostRanker-YetiRank-NDCG3": (2.35, 3.3),
    "CatBoostRanker-YetiRank-CTR": (2.76, 3.3),
    "CatBoostRanker-YetiRankPairwise": (2.37, 2.8),
}
# hours of the 20 seeds of one deep study (pre-season, in-season), estimated
SEED_HOURS = {
    "FT-Transformer": (1.0, 2.0),
    "TabNet": (2.7, 2.7),
    "LSTM-weather": (None, 1.0),
}
GPU = ["FT-Transformer", "TabNet", "LSTM-weather"]
STAGES = ["tuning_factorial", "tuning_phaseC", "tuning_ndcg3"]


def seeds_done(family, timing, num, cat, target) -> bool:
    """Deep models: 20 seeds on disk (other families are handled by submit_all_seeds)."""
    if family not in GPU:
        return True
    d = os.path.join(
        C.RESULTS, "seeds", "tuning_factorial", family, timing, num, cat, target
    )
    return all(
        os.path.exists(os.path.join(d, f"seed_{s}.parquet")) for s in range(1, 21)
    )


def done(family, timing, num, cat, target) -> bool:
    paths = [
        os.path.join(C.RESULTS, s, family, timing, num, cat, target) for s in STAGES
    ]
    if num == C.STAGE1_NUM_GROUP[timing] and cat == C.STAGE1_CAT_GROUP:
        paths.append(os.path.join(C.RESULTS, "tuning", family, timing, target))
    tuned = any(
        os.path.exists(os.path.join(p, "tuning_iterations.parquet")) for p in paths
    )
    # stage-1 deep studies (results/tuning) already have their seeds
    in_factorial = os.path.exists(os.path.join(paths[0], "tuning_iterations.parquet"))
    if not tuned:
        return False
    return seeds_done(family, timing, num, cat, target) if in_factorial else True


def all_cells(pool: str) -> list:
    out = []
    for family, hours in HOURS.items():
        if (family in GPU) != (pool == "gpu"):
            continue
        for timing, h in zip(TIMINGS, hours):
            if h is None:
                continue
            for num in C.NUM_GROUPS[timing]:
                for cat in C.CAT_GROUPS:
                    for target in C.TARGETS:
                        out.append((family, timing, num, cat, target))
    return out


def hours_of(cell) -> float:
    i = TIMINGS.index(cell[1])
    h = HOURS[cell[0]][i]
    if cell[0] in SEED_HOURS:
        h += SEED_HOURS[cell[0]][i]
    return h


def pack(todo: list, limit: float) -> list:
    """First-fit decreasing; a study longer than the limit gets its own job."""
    jobs = []
    for cell in sorted(todo, key=lambda c: -hours_of(c)):
        h = hours_of(cell)
        for job in jobs:
            if job[0] + h <= limit:
                job[0] += h
                job[1].append(cell)
                break
        else:
            jobs.append([h, [cell]])
    return jobs


def squeue(fmt: str) -> list:
    r = subprocess.run(
        ["squeue", "--me", "-r", "-h", "-o", fmt],
        capture_output=True,
        text=True,
        check=True,
    )
    return r.stdout.split()


def read_manifest() -> list:
    if not os.path.exists(MANIFEST):
        return []
    with open(MANIFEST) as fh:
        return [json.loads(line) for line in fh]


def sbatch(args: list) -> str:
    r = subprocess.run(
        ["sbatch", "--parsable"] + args, capture_output=True, text=True, check=True
    )
    return r.stdout.strip().split(";")[0]


def run(pool: str, submit: bool) -> None:
    queued = set(squeue("%i"))
    entries = read_manifest()
    busy, attempts = set(), {}
    for e in entries:
        for c in map(tuple, e["cells"]):
            attempts[c] = attempts.get(c, 0) + 1
            if e["job"] in queued:
                busy.add(c)
    missing = [c for c in all_cells(pool) if not done(*c)]
    todo = [c for c in missing if c not in busy and attempts.get(c, 0) < MAX_ATTEMPTS]
    given_up = [
        c for c in missing if c not in busy and attempts.get(c, 0) >= MAX_ATTEMPTS
    ]
    jobs = pack(todo, JOB_HOURS[pool])
    print(
        f"{pool}: {len(all_cells(pool))} cells, {len(missing)} not finished, "
        f"{len(busy)} queued, {len(todo)} to submit in {len(jobs)} jobs "
        f"(~{sum(h for h, _ in jobs):.0f} h), {len(given_up)} given up"
    )
    if not submit or not jobs:
        return
    stamp = time.strftime("%Y%m%d_%H%M%S") + f"_{os.getpid()}"
    folder = os.path.join(JOBS, f"{pool}_{stamp}")
    os.makedirs(folder)
    script = os.path.join("dev_code", "inventory", f"cells_{pool}.sbatch")
    if pool == "gpu":
        free = GPU_SLOTS - sum(
            p == "smallgpu" for p in squeue("%P")
        )  # includes the calling job
        jobs = jobs[: max(free, 0)]
    for k, (_, cells) in enumerate(jobs):
        with open(os.path.join(folder, f"task_{k}.txt"), "w") as fh:
            fh.writelines(",".join(c) + "\n" for c in cells)
    with open(MANIFEST, "a") as fh:
        if pool == "gpu":
            for k, (_, cells) in enumerate(jobs):
                job = sbatch(
                    [
                        f"--export=ALL,LIST={folder}/task_{k}.txt",
                        script,
                    ]
                )
                fh.write(json.dumps(dict(job=job, cells=cells)) + "\n")
                fh.flush()
            print(f"submitted {len(jobs)} GPU jobs")
        elif jobs:
            job = sbatch(
                [
                    f"--array=0-{len(jobs) - 1}",
                    f"--export=ALL,FOLDER={folder}",
                    script,
                ]
            )
            for k, (_, cells) in enumerate(jobs):
                fh.write(json.dumps(dict(job=f"{job}_{k}", cells=cells)) + "\n")
            fh.flush()
            # when the array has ended, resubmit whatever did not finish
            sweep = sbatch(
                [
                    f"--dependency=afterany:{job}",
                    os.path.join("dev_code", "inventory", "sweep_cpu.sbatch"),
                ]
            )
            print(f"submitted array {job} ({len(jobs)} tasks) and sweeper {sweep}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pool", choices=["gpu", "cpu"], required=True)
    ap.add_argument("--submit", action="store_true", help="otherwise only count")
    args = ap.parse_args()
    os.makedirs(JOBS, exist_ok=True)
    with open(os.path.join(JOBS, "lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args.pool, args.submit)


if __name__ == "__main__":
    main()

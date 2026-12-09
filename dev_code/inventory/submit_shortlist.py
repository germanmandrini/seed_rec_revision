"""Rush the deep models: tune + 20 seeds for a shortlist of cells.

Shortlist: per timing, the TOP configurations (numeric group x categorical group x
target) by the mean 20-seed ensemble top-1 yield over all non-deep families in
reports/tables/models_mean_yield_1.csv. Each deep family (FT-Transformer, TabNet,
LSTM-weather in-season) gets those cells. Cells that are finished, or already listed in a
queued or running job, are skipped. The jobs are written to the same manifest as
submit_cells.py, so its refill does not queue the same cells again on smallgpu.

Pools: smallgpu (L40, 12 h jobs; refills the shortlist first, then the full queue) or
cpu (standby, 4 h, one cell per job; the study resumes if the job is cut). The `ai`
partition is closed to the account (billing cap 0).

Usage: python dev_code/inventory/submit_shortlist_ai.py --pool smallgpu|cpu
           [--top 10] [--families FT-Transformer ...] [--max-cells N] [--submit]
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "models_revised"))
sys.path.insert(0, HERE)
import pandas as pd  # noqa: E402

import common as C  # noqa: E402
import submit_cells as S  # noqa: E402

RANKING = os.path.join(C.TABLES, "models_mean_yield_1.csv")
JOB_HOURS = 10.5  # packing target in L40 hours (limit 12 h)


def shortlist(top: int) -> dict:
    r = pd.read_csv(RANKING)
    r = r[~r["family"].isin(S.GPU + ["reference"])]
    parts = r["model"].str.split("/", expand=True)
    r["num"], r["cat"], r["target"] = parts[3], parts[4], parts[5]
    out = {}
    for timing in S.TIMINGS:
        g = r[(r["timing"] == timing) & r["target"].isin(C.TARGETS)]
        g = g[g["num"].isin(C.NUM_GROUPS[timing]) & g["cat"].isin(C.CAT_GROUPS)]
        m = (
            g.groupby(["num", "cat", "target"])["ens_top1"]
            .agg(["mean", "size"])
            .query("size >= 8")
            .sort_values("mean", ascending=False)
            .head(top)
        )
        out[timing] = m
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pool", choices=["smallgpu", "cpu"], required=True)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--families", nargs="*", default=S.GPU)
    ap.add_argument("--timings", nargs="*", default=list(S.TIMINGS))
    ap.add_argument("--max-cells", type=int, default=None)
    ap.add_argument("--submit", action="store_true")
    args = ap.parse_args()
    lists = shortlist(args.top)
    for timing, m in lists.items():
        print(f"\n{timing}: top {args.top} configurations (mean ensemble top-1)")
        print(m.round(1).to_string())
    queued = set(S.squeue("%i"))
    busy = {
        tuple(c) for e in S.read_manifest() if e["job"] in queued for c in e["cells"]
    }
    cells = []
    for family, hours in S.HOURS.items():
        if family not in args.families:
            continue
        for timing, h in zip(S.TIMINGS, hours):
            if h is None or timing not in args.timings:
                continue
            for num, cat, target in lists[timing].index:
                c = (family, timing, num, cat, target)
                if not S.done(*c) and c not in busy:
                    cells.append(c)
    if args.max_cells:
        cells = cells[: args.max_cells]
    # cpu: one cell per job; smallgpu: packed, and only as many as free submit slots
    jobs = S.pack(cells, JOB_HOURS if args.pool == "smallgpu" else 0)
    if args.pool == "smallgpu":
        free = S.GPU_SLOTS - sum(p == "smallgpu" for p in S.squeue("%P"))
        jobs = jobs[: max(free, 0)]
    print(
        f"\n{len(cells)} cells to run in {len(jobs)} jobs "
        f"(~{sum(h for h, _ in jobs):.0f} L40-hours); {len(busy)} cells already queued"
    )
    if not args.submit:
        return
    with open(os.path.join(S.JOBS, "lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        folder = os.path.join(S.JOBS, f"short_{time.strftime('%Y%m%d_%H%M%S')}")
        os.makedirs(folder)
        script = os.path.join(
            "dev_code", "inventory", f"cells_{args.pool}_short.sbatch"
        )
        with open(S.MANIFEST, "a") as fh:
            for k, (_, cs) in enumerate(jobs):
                task = os.path.join(folder, f"task_{k}.txt")
                with open(task, "w") as t:
                    t.writelines(",".join(c) + "\n" for c in cs)
                job = S.sbatch([f"--export=ALL,LIST={task}", script])
                fh.write(json.dumps(dict(job=job, cells=cs)) + "\n")
                fh.flush()
        print(f"submitted {len(jobs)} jobs to {args.pool}; lists in {folder}")


if __name__ == "__main__":
    main()

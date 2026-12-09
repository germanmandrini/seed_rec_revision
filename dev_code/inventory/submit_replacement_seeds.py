"""Replacement seeds for studies where some of seeds 1-20 crash in the solver.

For each CPU study with fewer than 20 seed files, submits seeds 21.. (twice the number
missing, in case some crash too). Selection of the final 20 (seeds 1-20 that exist, then
the lowest replacement seeds) is done when the ensembles are built.

Usage: python dev_code/inventory/submit_replacement_seeds.py [--submit]
"""

import argparse
import glob
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "models_revised"))
import common as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submit", action="store_true")
    args = ap.parse_args()
    lines = []
    for d in sorted(
        glob.glob(
            os.path.join(C.RESULTS, "tuning*", "**", "tuning_iterations.parquet"),
            recursive=True,
        )
    ):
        rel = os.path.relpath(os.path.dirname(d), C.RESULTS)
        sd = os.path.join(C.RESULTS, "seeds", rel)
        have = lambda s: os.path.exists(os.path.join(sd, f"seed_{s}.parquet"))
        if "YetiRankPairwise" not in rel:
            continue
        good = [s for s in range(1, 21 + 2 * 20) if have(s)]
        miss = 20 - len(good)
        if miss <= 0 or not os.path.isdir(sd):
            continue
        extra = [s for s in range(21, 21 + 2 * miss) if not have(s)]
        if not extra:
            print(rel, "still short, no replacement seeds left to try")
            continue
        lines.append(f"{rel},{' '.join(map(str, extra))}")
        print(rel, "missing", miss, "->", extra[0], "-", extra[-1])
    if not args.submit or not lines:
        return
    folder = os.path.abspath(
        os.path.join(C.RESULTS, "jobs", "seeds_repl_" + time.strftime("%Y%m%d_%H%M%S"))
    )
    os.makedirs(folder)
    for k, l in enumerate(lines):
        with open(os.path.join(folder, f"task_{k}.txt"), "x") as fh:
            fh.write(l + "\n")
    print(folder)
    sys.stdout.flush()
    cmd = f"sbatch --parsable --array=0-{len(lines)-1} --export=ALL,FOLDER={folder}"
    assert os.system(f"{cmd} dev_code/inventory/seeds_all.sbatch") == 0


if __name__ == "__main__":
    main()

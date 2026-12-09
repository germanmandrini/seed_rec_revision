"""Refit the best tuning iteration of one study on a chosen pool (validation check or
the 345 testing trials), with other random seeds.

Same features, target, hyperparameters and training rows as refit_seeds.py (best
iteration of the study by mean validation yield); only the held-out candidates differ.
The held-out year never enters features or training.

Output (never overwritten): <out>/<study path relative to results/>/seed_<s>.parquet
Usage: python testing/refit_testing.py --study-dir <results/.../target>
           --pool validation|testing --out <folder> --seeds 1 2 3 ... 20
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import common as C  # noqa: E402
import models as M  # noqa: E402
import pools  # noqa: E402
import study_utils as SU  # noqa: E402
import tune as T  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--study-dir", required=True)
    ap.add_argument("--pool", choices=["validation", "testing"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument(
        "--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
    )
    args = ap.parse_args()

    d = os.path.abspath(args.study_dir)
    rel = os.path.relpath(d, C.RESULTS)
    assert not rel.startswith(".."), f"{d} is not under {C.RESULTS}"
    out_dir = os.path.join(args.out, rel)
    os.makedirs(out_dir, exist_ok=True)
    todo = [
        s
        for s in args.seeds
        if not os.path.exists(os.path.join(out_dir, f"seed_{s}.parquet"))
    ]
    if not todo:
        print(f"all seeds done: {out_dir}")
        return

    info = json.load(open(os.path.join(d, "run_info.json")))
    fam, target = info["family"], info["target"]
    num, cat = info["num_features"], info["cat_features"]
    it = pd.read_parquet(os.path.join(d, "tuning_iterations.parquet"))
    best = it.sort_values(["val_yield", "iteration"], ascending=[False, True]).iloc[0]
    params = SU.best_params(d, int(best["iteration"]), fam)
    print(f"{rel}: iter {int(best['iteration'])}; params {params}; seeds {todo}")

    df, val_pool, _ = C.load_data(verbose=False)
    keys = pools.pool(df, val_pool, args.pool)
    print(f"{args.pool}: {keys['id_trial'].nunique()} trials", flush=True)
    folds = C.build_folds(df, keys, gh_plus=C.gh_level(num))
    for s in todo:
        t0 = time.time()
        preds = []
        for fold in folds:
            train, heldout = T.prep_fold(fold, num, target, cat)
            train = T.apply_variant(
                train,
                fold["year"],
                info.get("train_filter"),
                info.get("recency_halflife"),
            )
            heldout["pred"] = M.fit_predict(
                fam, params, train, heldout, num, target, s, args.threads, cat=cat
            )
            preds.append(
                heldout[
                    C.TRIAL_KEY + ["scenario", "product_brand", "yield_kg_ha", "pred"]
                ]
            )
        p = pd.concat(preds, ignore_index=True).assign(seed=s, target=target)
        final = os.path.join(out_dir, f"seed_{s}.parquet")
        tmp = f"{final}.{os.getpid()}.tmp"
        p.to_parquet(tmp, index=False)
        os.replace(tmp, final)
        print(f"  seed {s} done ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()

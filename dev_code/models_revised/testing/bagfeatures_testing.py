"""A tuned family on the linear bag's features, predicting a chosen pool (validation check or
the 345 testing trials).

Takes the best tuning iteration of a bag-feature study (tune_bagfeatures.py) and refits it with
other seeds on the fold features cached for the bag (built for every row of each fold, so the
testing rows have leak-free features: the held-out year never enters features or training).
Same features, target, hyperparameters and training rows as tune_bagfeatures.py; only the
held-out candidates differ.

Output (never overwritten): <out>/<study folder name>/seed_<s>.parquet
Usage: python testing/bagfeatures_testing.py --study-dir results/bag_features/<family>__<target>
           --pool validation|testing --out <folder> --seeds 1 2 ... 20
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "bag"))
sys.path.insert(0, HERE)
import bag_run as R  # noqa: E402
import common as C  # noqa: E402
import models as M  # noqa: E402
import pools  # noqa: E402
import study_utils as SU  # noqa: E402
import tune as T  # noqa: E402

warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--study-dir", required=True)
    ap.add_argument("--pool", choices=["validation", "testing", "all2"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--drop",
        nargs="*",
        default=[],
        help="numeric features to remove (ablation); the tuned hyperparameters are kept",
    )
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument(
        "--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
    )
    args = ap.parse_args()
    d = os.path.abspath(args.study_dir)
    out_dir = os.path.join(args.out, os.path.basename(d))
    os.makedirs(out_dir, exist_ok=True)
    todo = [
        s
        for s in args.seeds
        if not os.path.exists(os.path.join(out_dir, f"seed_{s}.parquet"))
    ]
    info = json.load(open(os.path.join(d, "run_info.json")))
    fam, target = info["family"], info["target"]
    num, cat = info["num_features"], info["cat_features"]
    assert all(c in num for c in args.drop), args.drop
    num = [c for c in num if c not in args.drop]
    it = pd.read_parquet(os.path.join(d, "tuning_iterations.parquet"))
    best = it.sort_values(["val_yield", "iteration"], ascending=[False, True]).iloc[0]
    params = SU.best_params(d, int(best["iteration"]), fam)
    print(f"{fam} {target}: iter {int(best['iteration'])}; params {params}", flush=True)

    df, val_pool, _ = C.load_data(verbose=False)
    keys = pools.pool(df, val_pool, args.pool)[pools.KEY]
    keys = keys.astype({"product_brand": str}).reset_index(drop=True)
    print(f"{args.pool}: {keys['id_trial'].nunique()} trials", flush=True)
    if (
        info["season"] == "in"
    ):  # fold features of the in-season bag (adds observed weather)
        cache = os.path.join(C.RESULTS, "bag_inseason", "cache")
    else:
        cache = os.path.join(C.RESULTS, "testing_trials", "bag", "cache")
    folds = []
    for y in R.YEARS:
        fold = pd.read_parquet(os.path.join(cache, f"fold_{y}.parquet"))
        train, held = R.split(fold, y, keys)
        folds.append({"year": y, "train": train, "heldout": held})
    for s in todo:
        t0 = time.time()
        out = []
        for fold in folds:
            train, held = T.prep_fold(fold, num, target, cat)
            held["pred"] = M.fit_predict(
                fam, params, train, held, num, target, s, args.threads, cat=cat
            )
            out.append(
                held[C.TRIAL_KEY + ["scenario", "product_brand", "yield_kg_ha", "pred"]]
            )
        p = pd.concat(out, ignore_index=True).assign(seed=s, target=target)
        final = os.path.join(out_dir, f"seed_{s}.parquet")
        p.to_parquet(f"{final}.tmp", index=False)
        os.replace(f"{final}.tmp", final)
        print(f"  seed {s} done ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()

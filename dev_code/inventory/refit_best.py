"""Refit the best tuning iteration of every study and save its predictions.

Best iteration: highest mean validation top-1 yield (ties: lowest number), as in
refit_seeds.py. Same settings, seed and threads as the study. Only validation candidate
rows are predicted. The studies are read only (settings from best_params.json).

Output (existing results are kept, never overwritten):
  results/best_iter/<study path relative to results/>/preds.parquet
  results/best_iter/<study path relative to results/>/run.json   stored and refit yield

Usage:
  python dev_code/inventory/refit_best.py --device cpu --chunk 0 --n-chunks 20
  python dev_code/inventory/refit_best.py --device gpu
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
import traceback
import warnings

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "models_revised"))
import common as C  # noqa: E402
import models as M  # noqa: E402
import study_utils as SU  # noqa: E402
import tune as T  # noqa: E402

warnings.filterwarnings("ignore")
OUT = os.path.join(C.RESULTS, "best_iter")
# the 2,165 studies of Phase 1; studies added later save their own predictions
STAGES = [
    "tuning",
    "tuning_factorial",
    "tuning_ghplus",
    "tuning_ndcg3",
    "tuning_phaseC",
]


def studies() -> pd.DataFrame:
    """Phase 1 studies: those with a best_params.json (copied studies)."""
    rows = []
    for stage in STAGES:
        pattern = os.path.join(C.RESULTS, stage, "**", "best_params.json")
        for f in glob.glob(pattern, recursive=True):
            d = os.path.dirname(f)
            info = json.load(open(os.path.join(d, "run_info.json")))
            it = pd.read_parquet(os.path.join(d, "tuning_iterations.parquet"))
            best = it.sort_values(
                ["val_yield", "iteration"], ascending=[False, True]
            ).iloc[0]
            assert json.load(open(f))["iteration"] == int(best["iteration"]), d
            rows.append(
                dict(
                    dir=d,
                    rel=os.path.relpath(d, C.RESULTS),
                    family=info["family"],
                    iteration=int(best["iteration"]),
                    val_yield=float(best["val_yield"]),
                    seconds=float(best["wall_s"]),
                )
            )
    out = pd.DataFrame(rows).sort_values("rel").reset_index(drop=True)
    out["device"] = out["family"].isin(M.GPU_FAMILIES).map({True: "gpu", False: "cpu"})
    return out


def chunks(t: pd.DataFrame, n: int) -> pd.Series:
    """Chunk number of each study, balanced by the stored run time."""
    load, out = [0.0] * n, pd.Series(0, index=t.index)
    for i, s in t["seconds"].sort_values(ascending=False, kind="stable").items():
        k = load.index(min(load))
        out[i] = k
        load[k] += s
    return out


def refit(row, df, val_pool, hrb_val, folds_by_gh) -> None:
    out = os.path.join(OUT, row.rel)
    path = os.path.join(out, "preds.parquet")
    if os.path.exists(path):
        return
    info = json.load(open(os.path.join(row.dir, "run_info.json")))
    fam, target = info["family"], info["target"]
    num, cat = info["num_features"], info["cat_features"]
    params = SU.best_params(row.dir, row.iteration, fam)
    level = C.gh_level(num)
    if level not in folds_by_gh:
        folds_by_gh[level] = C.build_folds(df, val_pool, gh_plus=level)
    t0 = time.time()
    preds = []
    for fold in folds_by_gh[level]:
        train, heldout = T.prep_fold(fold, num, target, cat)
        train = T.apply_variant(
            train,
            fold["year"],
            info.get("train_filter"),
            info.get("recency_halflife"),
        )
        heldout["pred"] = M.fit_predict(
            fam,
            params,
            train,
            heldout,
            num,
            target,
            info["seed"],
            info["threads"],
            cat=cat,
        )
        keys = C.TRIAL_KEY + ["scenario", "product_brand", "pool", "yield_kg_ha"]
        p = heldout[keys + ["pred"]].copy()
        p["obs_target"] = heldout[target].to_numpy()
        preds.append(p)
    p = pd.concat(preds, ignore_index=True)
    assert (p["pool"] == "validation").all() and len(p) == len(val_pool)
    rec = C.recommend(p, "pred").merge(hrb_val[C.TRIAL_KEY], on=C.TRIAL_KEY)
    assert len(rec) == len(hrb_val)
    os.makedirs(out, exist_ok=True)
    p.to_parquet(path, index=False)
    log = dict(
        study=row.rel,
        iteration=row.iteration,
        target=target,
        val_yield_stored=row.val_yield,
        val_yield_refit=float(rec["yield_kg_ha"].mean()),
        seconds=round(time.time() - t0, 1),
    )
    with open(os.path.join(out, "run.json"), "x") as fh:
        json.dump(log, fh)
    diff = log["val_yield_refit"] - row.val_yield
    print(f"{row.rel}: refit - stored {diff:+.2f} ({log['seconds']}s)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", choices=["cpu", "gpu"], required=True)
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--n-chunks", type=int, default=1)
    ap.add_argument("--only", nargs="+", help="study paths, for a local test")
    args = ap.parse_args()

    t = studies()
    assert len(t) == 2165, f"expected 2165 studies, found {len(t)}"
    t = t[t["device"] == args.device]
    if args.only:
        t = t[t["rel"].isin(args.only)]
    else:
        t = t[chunks(t, args.n_chunks) == args.chunk]
    print(f"{len(t)} studies, {t['seconds'].sum() / 3600:.1f} h stored run time")

    df, val_pool, hrb_val = C.load_data(verbose=False)
    folds_by_gh, failed = {}, []
    for row in t.itertuples():
        try:
            refit(row, df, val_pool, hrb_val, folds_by_gh)
        except Exception:
            failed.append(row.rel)
            traceback.print_exc()
    print(f"done; {len(failed)} failed: {failed}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

"""Training and inference time per model, plus package versions.

For each study given (default: the best study of each CPU family per timing in
models_index/candidates.csv), refit its best tuning iteration with seed 1 on every
LOYO fold, exactly as refit_seeds.py does, and time per fold:
  total_s    the whole M.fit_predict call (encoding, training, prediction)
  predict_s  time inside the model's predict call on the held-out rows (the library
             predict methods are wrapped with a timer; calls on other row counts, e.g.
             internal early-stopping checks, are not counted)
  train_s    total_s - predict_s (training, including feature encoding)
All studies run one after another in one job, so they share the node and the thread
count. Predictions are not saved or scored.

Outputs (never overwritten):
  results/timing/timing<tag>.parquet   one row per study x fold
  results/timing/versions<tag>.json    packages, CPU model, threads, node

Usage: python timing.py [--studies <rel> ...] [--tag _extra] [--out-dir DIR]
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import platform
import socket
import sys
import time
from importlib.metadata import version

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import models as M  # noqa: E402
import study_utils as SU  # noqa: E402
import tune as T  # noqa: E402

OUT_DIR = os.path.join(C.RESULTS, "timing")
PACKAGES = [
    "numpy",
    "pandas",
    "scikit-learn",
    "catboost",
    "xgboost",
    "lightgbm",
    "torch",
    "pytorch-tabnet",
    "optuna",
    "scipy",
]

_n_heldout = [None]
_predict_s = []
_depth = [0]


def _wrap(cls):
    f = cls.predict

    @functools.wraps(f)
    def timed(self, X, *a, **k):
        _depth[0] += 1
        t = time.perf_counter()
        try:
            return f(self, X, *a, **k)
        finally:
            dt = time.perf_counter() - t
            _depth[0] -= 1
            if _depth[0] == 0 and len(X) == _n_heldout[0]:
                _predict_s.append(dt)

    cls.predict = timed


def patch_predict():
    import catboost as cb
    import lightgbm as lgb
    import xgboost as xgb
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import ElasticNet, Lasso, Ridge
    from sklearn.neural_network import MLPRegressor

    for cls in (
        cb.CatBoostRegressor,
        cb.CatBoostRanker,
        lgb.LGBMRegressor,
        lgb.LGBMRanker,
        xgb.XGBRegressor,
        xgb.XGBRanker,
        RandomForestRegressor,
        Ridge,
        Lasso,
        ElasticNet,
        MLPRegressor,
    ):
        _wrap(cls)


def cpu_model() -> str:
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--studies", nargs="*", help="study paths relative to results/")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument(
        "--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
    )
    args = ap.parse_args()
    out_pq = os.path.join(args.out_dir, f"timing{args.tag}.parquet")
    out_js = os.path.join(args.out_dir, f"versions{args.tag}.json")
    for f in (out_pq, out_js):
        assert not os.path.exists(f), f"exists, not overwriting: {f}"

    if args.studies:
        studies = args.studies
    else:
        cand = pd.read_csv(os.path.join(C.REPO, "models_index", "candidates.csv"))
        studies = cand.loc[cand["best_of_family"] & ~cand["gpu"], "study"].tolist()
    patch_predict()
    df, val_pool, _ = C.load_data(verbose=False)
    folds_by_gh = {}
    rows = []
    for rel in studies:
        d = os.path.join(C.RESULTS, rel)
        info = json.load(open(os.path.join(d, "run_info.json")))
        fam, target = info["family"], info["target"]
        num, cat = info["num_features"], info["cat_features"]
        assert fam not in M.GPU_FAMILIES, f"GPU family on a CPU timing run: {rel}"
        it = pd.read_parquet(os.path.join(d, "tuning_iterations.parquet"))
        best = it.sort_values(["val_yield", "iteration"], ascending=[False, True])
        params = SU.best_params(d, int(best.iloc[0]["iteration"]), fam)
        gh = C.gh_level(num)
        if gh not in folds_by_gh:
            folds_by_gh[gh] = C.build_folds(df, val_pool, gh_plus=gh)
        for fold in folds_by_gh[gh]:
            train, heldout = T.prep_fold(fold, num, target, cat)
            train = T.apply_variant(
                train,
                fold["year"],
                info.get("train_filter"),
                info.get("recency_halflife"),
            )
            _n_heldout[0] = len(heldout)
            _predict_s.clear()
            t0 = time.perf_counter()
            M.fit_predict(
                fam, params, train, heldout, num, target, 1, args.threads, cat=cat
            )
            total = time.perf_counter() - t0
            assert len(_predict_s) == 1, f"{rel}: {len(_predict_s)} predict calls timed"
            rows.append(
                dict(
                    study=rel,
                    family=fam,
                    year=int(fold["year"]),
                    n_train=len(train),
                    n_heldout=len(heldout),
                    total_s=total,
                    predict_s=_predict_s[0],
                    train_s=total - _predict_s[0],
                )
            )
        r = pd.DataFrame([x for x in rows if x["study"] == rel])
        print(
            f"{rel}: train {r['train_s'].mean():.2f} s/fold, predict "
            f"{r['predict_s'].mean() * 1e3:.1f} ms/fold",
            flush=True,
        )
    os.makedirs(args.out_dir, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out_pq, index=False)
    meta = dict(
        python=platform.python_version(),
        packages={p: version(p) for p in PACKAGES},
        cpu=cpu_model(),
        threads=args.threads,
        node=socket.gethostname(),
        slurm_job=os.environ.get("SLURM_JOB_ID"),
        date=time.strftime("%Y-%m-%d %H:%M"),
    )
    with open(out_js, "w") as fh:
        json.dump(meta, fh, indent=2)
    print(json.dumps(meta, indent=2))
    print(f"wrote {out_pq}\nwrote {out_js}")


if __name__ == "__main__":
    main()

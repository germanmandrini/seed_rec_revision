"""Predictions of N random tuning iterations of every pre-season study, for the figure.

Iterations are drawn at random (not by score) from each Phase 1 pre-season study with
one of the three targets. Settings, seed and threads are those of the iteration. Only
validation candidate rows are predicted. The studies are read only.

Output (existing files are kept, never overwritten):
  results/figure2/full/preds/<name>.parquet
  results/figure2/full/log/<name>.json    stored and refit delta

Usage:
  python dev_code/figure/refit_figure.py --check-params
  python dev_code/figure/refit_figure.py --device cpu --chunk 0 --n-chunks 40
  python dev_code/figure/refit_figure.py --device gpu
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
import warnings
import zlib

import numpy as np
import optuna
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "models_revised"))
sys.path.insert(0, os.path.join(HERE, "..", "inventory"))
import common as C  # noqa: E402
import models as M  # noqa: E402
import refit_best as RB  # noqa: E402
import tune as T  # noqa: E402

warnings.filterwarnings("ignore")
OUT = os.path.join(C.RESULTS, "figure2", "full")
N_PER_STUDY = 5
SAMPLE_SEED = 1


class Stored:
    """Optuna-like object that returns the stored values of one iteration."""

    def __init__(self, row: dict):
        self.row = {k[3:]: v for k, v in row.items() if k.startswith("hp_")}

    def suggest_int(self, name, *args, **kwargs):
        return int(float(self.row[name]))

    def suggest_float(self, name, *args, **kwargs):
        return float(self.row[name])

    def suggest_categorical(self, name, choices):
        v = self.row[name]
        missing = v is None or (not isinstance(v, str) and pd.isna(v)) or v == "None"
        for c in choices:
            if c is None and missing:
                return c
            if c is not None and not missing:
                if isinstance(c, str) and str(v) == c:
                    return c
                if not isinstance(c, str):
                    try:
                        if float(v) == float(c):
                            return c
                    except ValueError:
                        pass
        raise ValueError(f"{name}={v!r} not in {choices}")


def records(frame: pd.DataFrame) -> list:
    """Rows as dicts, keeping each column's type."""
    columns = {c: frame[c].tolist() for c in frame.columns}
    return [{c: columns[c][i] for c in columns} for i in range(len(frame))]


def params_of(row: dict, family: str) -> dict:
    return M.suggest_params(Stored(row), family)


def check_params():
    t = RB.studies()
    bad = []
    for s in t.itertuples():
        it = pd.read_parquet(os.path.join(s.dir, "tuning_iterations.parquet"))
        row = records(it[it["iteration"] == s.iteration])[0]
        with open(os.path.join(s.dir, "best_params.json")) as fh:
            saved = json.load(fh)["params"]
        want = M.suggest_params(optuna.trial.FixedTrial(saved), s.family)
        try:
            got = params_of(row, s.family)
            same = got.keys() == want.keys() and all(
                (
                    np.isclose(got[k], want[k], rtol=1e-12, atol=0)
                    if isinstance(want[k], float)
                    else got[k] == want[k]
                )
                for k in want
            )
        except Exception as e:
            got, same = repr(e), False
        if not same:
            bad.append((s.rel, want, got))
    print(f"{len(t)} studies checked, {len(bad)} differ")
    for b in bad[:5]:
        print(b)
    sys.exit(1 if bad else 0)


def sample(device: str) -> list:
    """(study row, iteration row) pairs."""
    t = RB.studies()
    t = t[t["device"] == device].reset_index(drop=True)
    jobs = []
    for s in t.itertuples():
        with open(os.path.join(s.dir, "run_info.json")) as fh:
            info = json.load(fh)
        if info["feature_set"] != "preseason" or info["target"] not in C.TARGETS:
            continue
        it = pd.read_parquet(os.path.join(s.dir, "tuning_iterations.parquet"))
        it = it.sort_values("iteration").reset_index(drop=True)
        rng = np.random.default_rng([SAMPLE_SEED, zlib.crc32(s.rel.encode())])
        pick = rng.choice(len(it), min(N_PER_STUDY, len(it)), replace=False)
        for row in records(it.iloc[np.sort(pick)]):
            jobs.append((s.rel, s.dir, info, row))
    return jobs


def refit(rel, study_dir, info, row, val_pool, hrb_val, df, folds_by_gh):
    i = int(row["iteration"])
    name = rel.replace("/", "__") + f"__iter_{i:04d}"
    path = os.path.join(OUT, "preds", name + ".parquet")
    log_path = os.path.join(OUT, "log", name + ".json")
    if os.path.exists(log_path):
        return
    fam, target = info["family"], info["target"]
    num, cat = info["num_features"], info["cat_features"]
    params = params_of(row, fam)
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
        p = heldout[C.TRIAL_KEY + ["product_brand", "pool", "yield_kg_ha", "pred"]]
        preds.append(p.assign(obs_target=heldout[target].to_numpy()))
    p = pd.concat(preds, ignore_index=True)
    assert (p["pool"] == "validation").all() and len(p) == len(val_pool)
    rec = C.recommend(p, "pred").merge(hrb_val, on=C.TRIAL_KEY)
    p.to_parquet(path, index=False)
    log = dict(
        family=fam,
        target=target,
        iteration=i,
        study=rel,
        delta_stored=float(row["val_delta"]),
        delta_refit=float((rec["yield_kg_ha"] - rec["yield_hrb"]).mean()),
        seconds=round(time.time() - t0, 1),
    )
    with open(log_path, "w") as fh:
        json.dump(log, fh)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check-params", action="store_true")
    ap.add_argument("--device", choices=["cpu", "gpu"])
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--n-chunks", type=int, default=1)
    ap.add_argument("--limit", type=int, help="first few only, for a local test")
    args = ap.parse_args()
    if args.check_params:
        check_params()

    os.makedirs(os.path.join(OUT, "preds"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "log"), exist_ok=True)
    jobs = sample(args.device)
    # every n-th iteration: studies of all families are spread over the chunks
    jobs = jobs[args.chunk :: args.n_chunks][: args.limit]
    print(f"{len(jobs)} iterations")
    df, val_pool, hrb_val = C.load_data(verbose=False)
    folds_by_gh, failed = {}, 0
    for rel, study_dir, info, row in jobs:
        try:
            refit(rel, study_dir, info, row, val_pool, hrb_val, df, folds_by_gh)
        except Exception:
            failed += 1
            traceback.print_exc()
    print(f"done; {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

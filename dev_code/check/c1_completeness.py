"""Step 1: study files, seed files and prediction files are complete and consistent.

Reads only. Writes reports/check/c1_*.csv (never overwritten).
Usage: python dev_code/check/c1_completeness.py
"""

from __future__ import annotations

import glob
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

import lib as L

sys.path.insert(0, os.path.join(L.REPO, "dev_code", "models_revised"))
import common as C  # noqa: E402  (feature group definitions only)

CPU = (
    "Ridge Lasso ElasticNet XGBoost RandomForest LightGBM MLP-128x64 MLP-256x128x64 "
    "CatBoost CatBoostRanker-QueryRMSE CatBoostRanker-YetiRank"
).split()


def expected_grid():
    """Stage 1 + full factorial, from the submit scripts."""
    out = set()
    for fam, fs, t in itertools.product(
        CPU + ["FT-Transformer", "TabNet"], C.FEATURE_SETS, C.TARGETS
    ):
        out.add(f"tuning/{fam}/{fs}/{t}")
    out |= {f"tuning/LSTM-weather/inseason/{t}" for t in C.TARGETS}
    for fam, fs, t in itertools.product(CPU, C.FEATURE_SETS, C.TARGETS):
        for num, cat in itertools.product(C.NUM_GROUPS[fs], C.CAT_GROUPS):
            if not (num == C.STAGE1_NUM_GROUP[fs] and cat == "brand_scn"):
                out.add(f"tuning_factorial/{fam}/{fs}/{num}/{cat}/{t}")
    return out


def check_study(rel):
    d = os.path.join(L.RESULTS, rel)
    need = ["run_info.json", "tuning_iterations.parquet", "best_params.json"]
    missing = [f for f in need if not os.path.exists(os.path.join(d, f))]
    row = {"study": rel, "missing": ",".join(missing)}
    if missing:
        return row
    info = json.load(open(os.path.join(d, "run_info.json")))
    it = pd.read_parquet(os.path.join(d, "tuning_iterations.parquet"))
    bp = json.load(open(os.path.join(d, "best_params.json")))
    parts = rel.split("/")
    problems = []
    if parts[0] == "tuning":
        fam, fs, target = parts[1:]
        num, cat = C.FEATURE_SETS[fs], C.CAT
    else:
        fam, fs, ng, cg, target = parts[1:]
        target = target.split("__")[0]
        groups = {**C.NUM_GROUPS[fs], **C.EXTRA_NUM_GROUPS.get(fs, {})}
        num, cat = groups[ng], C.CAT_GROUPS[cg]
    for name, a, b in [
        ("family", info["family"], fam),
        ("season", info["feature_set"], fs),
        ("target", info["target"], target),
        ("num_features", info["num_features"], num),
        ("cat_features", info["cat_features"], cat),
        ("smoke", info["smoke"], False),
        ("tuning_seed", info["seed"], 42),
        ("n_val_trials", info["n_validation_trials"], 295),
        ("hrb_mean", round(info["hrb_validation_mean"], 1), 4577.3),
    ]:
        if a != b:
            problems.append(name)
    if it["iteration"].duplicated().any():
        problems.append("duplicate_iterations")
    if not np.isfinite(it["val_yield"]).all():
        problems.append("non_finite_val_yield")
    gap = it["val_yield"] - it["val_delta"] - info["hrb_validation_mean"]
    if gap.abs().max() > 0.01:
        problems.append("delta_inconsistent")
    best = it.sort_values(["val_yield", "iteration"], ascending=[False, True]).iloc[0]
    if int(best["iteration"]) != bp["iteration"]:
        problems.append("best_params_not_best_iteration")
    for k, v in bp["params"].items():
        stored = best.get(f"hp_{k}")
        if isinstance(v, float):
            same = np.isclose(float(stored), v, rtol=1e-9)
        else:
            same = str(stored) == str(v) or stored == v
        if not same:
            problems.append(f"param_{k}")
    row.update(
        n_iter=info["n_iter"],
        n_complete=len(it),
        best_iteration=int(best["iteration"]),
        best_val_yield=float(best["val_yield"]),
        versions=json.dumps(info["versions"], sort_keys=True),
        problems=",".join(problems),
    )
    return row


def check_predictions(cand, scorer):
    ref = cand.set_index(scorer.key)
    rows = []

    def one(path, model, seed):
        p = pd.read_parquet(path)
        k = pd.MultiIndex.from_frame(p[L.KEY].astype(str))
        r = {
            "model": model,
            "file": os.path.relpath(path, L.REPO),
            "rows": len(p),
            "duplicated": int(k.duplicated().sum()),
            "missing": int((~scorer.key.isin(k)).sum()),
            "extra": int((~k.isin(scorer.key)).sum()),
            "bad_pred": int((~np.isfinite(p["pred"].astype(float))).sum()),
        }
        m = ref.reindex(k)
        if "yield_kg_ha" in p:
            r["yield_mismatch"] = int(
                (~np.isclose(p["yield_kg_ha"], m["yield_kg_ha"], rtol=1e-6)).sum()
            )
        if "scenario" in p:
            r["scenario_mismatch"] = int(
                (p["scenario"].astype(str).to_numpy() != m["scenario"].to_numpy()).sum()
            )
        if "pool" in p:
            r["not_validation"] = int((p["pool"] != "validation").sum())
        if seed is not None and "seed" in p:
            r["seed_column_wrong"] = int((p["seed"] != seed).sum())
        if "target" in p:
            r["target_wrong"] = int(
                (p["target"] != model.split("/")[-1].split("__")[0]).sum()
            )
        rows.append(r)

    for study, files in L.seeded_studies().items():
        for f in files:
            name = os.path.basename(f)
            seed = int(name[5:-8]) if name.startswith("seed_") else None
            one(f, study, seed)
    one(L.BLUP_FILE, "BLUP", None)
    for s in [2026] + list(range(1, 21)):
        one(L.bag_file(s), L.BAG, s)
    return pd.DataFrame(rows).fillna(0)


def main():
    studies = sorted(
        os.path.relpath(os.path.dirname(f), L.RESULTS)
        for f in glob.glob(
            os.path.join(L.RESULTS, "tuning*", "**", "run_info.json"), recursive=True
        )
    )
    expected = expected_grid()
    grid = {s for s in studies if s.split("/")[0] in ("tuning", "tuning_factorial")}
    print(f"studies on disk {len(studies)}; stage1+factorial expected {len(expected)}")
    print(f"  missing {len(expected - grid)}, unexpected {len(grid - expected)}")
    other = pd.Series([s.split("/")[0] for s in studies if s not in grid])
    print("  later rounds:", other.value_counts().to_dict())

    t = pd.DataFrame([check_study(s) for s in studies])
    L.save(t.drop(columns="versions"), "c1_studies.csv")
    print("studies with a missing file:", (t["missing"] != "").sum())
    print("studies with problems:", (t["problems"].fillna("") != "").sum())
    print(t["problems"][t["problems"].fillna("") != ""].value_counts().to_string())
    print("distinct version sets:", t["versions"].nunique())
    short = t[t["n_complete"] != t["n_iter"]]
    print(f"studies with completed iterations != n_iter: {len(short)}")
    print(short[["study", "n_iter", "n_complete"]].to_string(index=False))

    seeded = L.seeded_studies()
    names = [f"seed_{s}.parquet" for s in range(1, 21)]
    wrong = [
        s
        for s, f in seeded.items()
        if sorted(os.path.basename(x) for x in f) != sorted(names)
    ]
    c = pd.read_csv(os.path.join(L.REPO, "models_index", "candidates.csv"))
    print(f"seeded studies {len(seeded)}; without exactly seeds 1-20: {len(wrong)}")
    print(
        f"  candidates.csv {len(c)}, without seeds {len(set(c['study']) - set(seeded))}"
    )
    print(f"  seeded but not a study: {len(set(seeded) - set(studies))}")
    extra = sorted(set(seeded) - set(c["study"]))
    print(
        f"  seeded, not in candidates.csv: {len(extra)}",
        pd.Series([s.split("/")[0] for s in extra]).value_counts().to_dict(),
    )

    cand = L.candidates(L.load_data())
    scorer = L.Scorer(cand)
    print(f"validation candidates {len(cand)} rows, {len(scorer.trials)} trials")
    p = check_predictions(cand, scorer)
    L.save(p, "c1_prediction_files.csv")
    bad_cols = [c for c in p.columns if c not in ("model", "file", "rows")]
    print(f"prediction files {len(p)}; rows per file {sorted(p['rows'].unique())}")
    print("totals of problems:", p[bad_cols].sum().to_dict())


if __name__ == "__main__":
    main()

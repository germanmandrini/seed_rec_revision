"""Step 3: recompute top-1 and top-5 yield and delta vs the HRB with own code and compare
with reports/tables/validation_topk.csv. Also: effect of ties, seed variation, and the
tuning value of each seeded study's best iteration against its seeds.

Reads only. Usage: python dev_code/check/c3_reproduce.py
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

import lib as L


def main():
    cand = L.candidates(L.load_data())
    sc = L.Scorer(cand)
    hrb = cand["hrb"].to_numpy()
    studies = L.seeded_studies()
    scores = {"HRB": hrb}
    for s in studies:
        scores[s] = sc.ensemble(L.seed_files(s))
    scores["BLUP"] = sc.align(L.BLUP_FILE)
    scores[L.BAG] = sc.align(L.bag_file(2026))

    base = {(k, t): sc.topk(hrb, k, t) for k in (1, 5) for t in ("first", "expected")}
    rows = []
    for name, s in scores.items():
        row = {"model": name}
        for k in (1, 5):
            v = sc.topk(s, k)
            row[f"top{k}_yield"] = v.mean()
            row[f"top{k}_delta"] = (v - base[k, "first"]).mean()
            e = sc.topk(s, k, "expected")
            row[f"top{k}_delta_random_ties"] = (e - base[k, "expected"]).mean()
        tied = [(s[i] == s[i].max()).sum() > 1 for i in sc.rows]
        row["trials_tied_at_top1"] = int(np.sum(tied))
        rows.append(row)
    out = pd.DataFrame(rows)

    ref = pd.read_csv(os.path.join(L.REPO, "reports", "tables", "validation_topk.csv"))
    ref["model"] = ref["model"].replace({"linear bag": L.BAG})
    m = out.merge(
        ref, on="model", how="outer", suffixes=("", "_stored"), indicator=True
    )
    print(
        "models: mine",
        len(out),
        "stored",
        len(ref),
        m["_merge"].value_counts().to_dict(),
    )
    for c in ["top1_yield", "top1_delta", "top5_yield", "top5_delta"]:
        diff = (m[c].round(1) - m[f"{c}_stored"]).abs()
        m[f"{c}_diff"] = diff.round(3)
        print(
            f"  {c}: max abs diff {diff.max():.3f}, rows differing by > 0.05: {(diff > 0.05).sum()}"
        )
    L.save(
        m.drop(columns="_merge").sort_values("top1_yield", ascending=False).round(3),
        "c3_topk_compare.csv",
    )
    print(out[out.model.isin(["HRB", "BLUP", L.BAG])].round(2).to_string(index=False))

    shift = (out["top1_delta_random_ties"] - out["top1_delta"]).abs()
    print(
        f"ties: models with a tie at top-1 in any trial {(out.trials_tied_at_top1 > 0).sum()}; "
        f"top-1 delta shift under random ties: max {shift.max():.1f}, > 5 kg/ha in {(shift > 5).sum()}"
    )
    shift5 = (out["top5_delta_random_ties"] - out["top5_delta"]).abs()
    print(
        f"      top-5 delta shift: max {shift5.max():.1f}, > 5 kg/ha in {(shift5 > 5).sum()}"
    )

    # --- seeds, and the tuning value of the refitted iteration -----------------------
    rows = []
    for s, files in studies.items():
        preds = [sc.align(f) for f in L.seed_files(s)]
        v1 = np.array([sc.topk(p, 1).mean() for p in preds])
        v5 = np.array([sc.topk(p, 5).mean() for p in preds])
        it = pd.read_parquet(os.path.join(L.RESULTS, s, "tuning_iterations.parquet"))
        rows.append(
            {
                "model": s,
                "family": s.split("/")[1],
                "distinct_seed_predictions": len({p.tobytes() for p in preds}),
                "tuning_val_yield_seed42": it["val_yield"].max(),
                "seed_top1_mean": v1.mean(),
                "seed_top1_sd": v1.std(ddof=1),
                "seed_top1_min": v1.min(),
                "seed_top1_max": v1.max(),
                "seed_top5_mean": v5.mean(),
                "seed_top5_sd": v5.std(ddof=1),
                "ensemble_top1": out.set_index("model").loc[s, "top1_yield"],
            }
        )
    t = pd.DataFrame(rows)
    L.save(t.round(3), "c3_seed_spread_all.csv")
    det = t[t["distinct_seed_predictions"] == 1]
    gap = (det["tuning_val_yield_seed42"] - det["seed_top1_mean"]).abs()
    print(
        f"studies with 20 identical seeds: {len(det)} ({det.family.value_counts().to_dict()})"
    )
    if len(det):
        print(
            f"  their seed top-1 vs stored tuning value: max abs diff {gap.max():.4f}"
        )
    sto = t[t["distinct_seed_predictions"] > 1]
    opt = sto["tuning_val_yield_seed42"] - sto["seed_top1_mean"]
    print(
        f"stochastic studies {len(sto)}: tuning value minus mean of seeds 1-20: "
        f"mean {opt.mean():+.1f}, median {opt.median():+.1f}, > 0 in {(opt > 0).mean():.0%}"
    )
    above = (sto["tuning_val_yield_seed42"] > sto["seed_top1_max"]).sum()
    print(f"  tuning value above all 20 seeds: {above}")
    few = t[(t.distinct_seed_predictions > 1) & (t.distinct_seed_predictions < 20)]
    print(
        "partly identical seeds:",
        (
            few[["model", "distinct_seed_predictions"]].to_string(index=False)
            if len(few)
            else "none"
        ),
    )


if __name__ == "__main__":
    main()

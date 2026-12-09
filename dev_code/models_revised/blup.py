"""BLUP model on the validation trials.

For each held-out year T and each scenario with validation trials in T: fit
  yield_kg_ha ~ 1 + (1 | genotype) + (1 | trial)   (REML, crossed random effects)
on the scenario's rows of the other years, rank genotypes by their BLUP and recommend
the highest-ranked seen genotype of each trial.

Output (never overwritten): results/blup/{scores,variance_components}.parquet
  scores: candidate key + pred (intercept + genotype BLUP)

Usage: python blup.py
"""

from __future__ import annotations

import os
import sys
import time
import warnings

import pandas as pd
import statsmodels.formula.api as smf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as CM  # noqa: E402

warnings.filterwarnings("ignore")
OUT = os.path.join(CM.RESULTS, "blup")


def fit_blup(train: pd.DataFrame):
    """REML fit of yield ~ 1 + (1|genotype) + (1|trial), crossed random effects."""
    d = train[["product_brand", "id_trial", "yield_kg_ha"]].copy()
    d["one"] = 1
    model = smf.mixedlm(
        "yield_kg_ha ~ 1",
        d,
        groups="one",
        re_formula="0",
        vc_formula={
            "geno": "0 + C(product_brand)",
            "trial": "0 + C(id_trial)",
        },
    )
    res, method_used = None, None
    for method in ("lbfgs", "powell", "nm"):
        try:
            res = model.fit(reml=True, method=[method])
        except Exception:  # noqa: BLE001 - try the next optimizer
            continue
        method_used = method
        if res.converged:
            break
    if res is None:
        raise RuntimeError("MixedLM failed with all optimizers")

    re = res.random_effects[1]
    geno = re[re.index.str.startswith("geno[")]
    blup = pd.DataFrame(
        {
            "product_brand": geno.index.str.extract(
                r"C\(product_brand\)\[(.*)\]\]$", expand=False
            ),
            "blup": geno.to_numpy(),
        }
    )
    vc = dict(zip(model.exog_vc.names, res.vcomp))
    info = {
        "var_geno": vc["geno"],
        "var_trial": vc["trial"],
        "var_resid": res.scale,
        "intercept": res.fe_params["Intercept"],
        "converged": bool(res.converged),
        "optimizer": method_used,
    }
    return blup, info


def main():
    assert not os.path.exists(OUT), f"exists, not overwriting: {OUT}"
    df, val_pool, hrb_val = CM.load_data()
    scores, vc = [], []
    for year, scn in (
        val_pool[["year", "scenario"]]
        .drop_duplicates()
        .sort_values(["year", "scenario"])
        .itertuples(index=False)
    ):
        t0 = time.time()
        train = df[(df["scenario"] == scn) & (df["year"] != year)]
        blup, info = fit_blup(train)
        rows = val_pool[(val_pool["year"] == year) & (val_pool["scenario"] == scn)]
        m = rows[CM.TRIAL_KEY + ["scenario", "product_brand", "yield_kg_ha"]].merge(
            blup, on="product_brand", how="left"
        )
        assert m["blup"].notna().all(), (year, scn)
        m["pred"] = info["intercept"] + m.pop("blup")
        scores.append(m)
        vc.append(dict(year=year, scenario=scn, **info))
        print(f"{year} {scn}: {len(train)} rows, {time.time() - t0:.0f}s", flush=True)
    p = pd.concat(scores, ignore_index=True)
    assert len(p) == len(val_pool)
    os.makedirs(OUT)
    p.to_parquet(os.path.join(OUT, "scores.parquet"), index=False)
    pd.DataFrame(vc).to_parquet(os.path.join(OUT, "variance_components.parquet"))
    rec = CM.recommend(p, "pred").merge(hrb_val, on=CM.TRIAL_KEY)
    d = rec["yield_kg_ha"] - rec["yield_hrb"]
    print(f"top-1 yield {rec['yield_kg_ha'].mean():.1f}, delta vs HRB {d.mean():+.1f}")


if __name__ == "__main__":
    main()

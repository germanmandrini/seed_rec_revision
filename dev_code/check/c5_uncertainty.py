"""Step 5: uncertainty of the leading models' top-1 and top-5 deltas vs the HRB.

Leading models: Linear bag, BLUP, the 5 best seeded studies by top-1 yield in each
season, and the best by top-5 yield in each season (chosen on the same validation
trials, so the intervals do not account for that choice).

Cluster bootstrap, 10,000 draws, percentile 95% intervals; clusters are location-years
(and scenario-years as a sensitivity analysis). Seeds / member redraws are held fixed
inside the bootstrap; their spread is reported separately.

Reads only. Usage: python dev_code/check/c5_uncertainty.py
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

import lib as L

DRAWS, SEED = 10_000, 20261128


def season(model):
    return "in" if "/inseason/" in model else "pre"


def leaders():
    t = pd.read_csv(os.path.join(L.REPORTS, "c3_topk_compare.csv"))
    t = t[t["model"].str.contains("/")]
    picked = []
    for s in ("pre", "in"):
        x = t[t["model"].map(season) == s]
        picked += list(x.nlargest(5, "top1_yield")["model"])
        picked += list(x.nlargest(1, "top5_yield")["model"])
    return list(dict.fromkeys(picked))


def boot(values, cluster):
    """values: (trials x models). Mean over trials, resampling whole clusters."""
    code = pd.factorize(cluster)[0]
    n = code.max() + 1
    sums = np.zeros((n, values.shape[1]))
    np.add.at(sums, code, values)
    size = np.bincount(code).astype(float)
    rng = np.random.default_rng(SEED)
    w = rng.multinomial(n, np.full(n, 1 / n), size=DRAWS).astype(float)
    return (w @ sums) / (w @ size)[:, None], n


def main():
    cand = L.candidates(L.load_data())
    sc = L.Scorer(cand)
    hrb = cand["hrb"].to_numpy()
    models = [L.BAG, "BLUP"] + leaders()
    scores = {L.BAG: sc.align(L.bag_file(2026)), "BLUP": sc.align(L.BLUP_FILE)}
    for m in models[2:]:
        scores[m] = sc.ensemble(L.seed_files(m))
    base = {k: sc.topk(hrb, k) for k in (1, 5)}
    delta = {
        k: np.column_stack([sc.topk(scores[m], k) - base[k] for m in models])
        for k in (1, 5)
    }

    trials = sc.trials
    clusters = {
        "location-year": trials["id_loc"].astype(str)
        + "|"
        + trials["year"].astype(str),
        "scenario-year": trials["scenario"] + "|" + trials["year"].astype(str),
    }
    ci, vs_bag = [], []
    for kind, cl in clusters.items():
        for k in (1, 5):
            draws, n = boot(delta[k], cl)
            for j, m in enumerate(models):
                d = delta[k][:, j]
                lo, hi = np.percentile(draws[:, j], [2.5, 97.5])
                ci.append(
                    dict(
                        model=m,
                        season=season(m),
                        k=k,
                        clusters=kind,
                        n_clusters=n,
                        delta=d.mean(),
                        lo=lo,
                        hi=hi,
                        wins=int((d > 0).sum()),
                        ties=int((d == 0).sum()),
                        losses=int((d < 0).sum()),
                    )
                )
                if j:
                    diff = draws[:, 0] - draws[:, j]
                    lo, hi = np.percentile(diff, [2.5, 97.5])
                    vs_bag.append(
                        dict(
                            other=m,
                            k=k,
                            clusters=kind,
                            bag_minus_other=delta[k][:, 0].mean() - d.mean(),
                            lo=lo,
                            hi=hi,
                        )
                    )
    ci, vs_bag = pd.DataFrame(ci), pd.DataFrame(vs_bag)
    L.save(ci.round(2), "c5_bootstrap.csv")
    L.save(vs_bag.round(2), "c5_linear_bag_minus_others.csv")

    years = []
    for k in (1, 5):
        d = (
            pd.DataFrame(delta[k], columns=models)
            .groupby(trials["year"].to_numpy())
            .mean()
        )
        for m in models:
            years.append(dict(model=m, k=k, **{str(y): v for y, v in d[m].items()}))
    years = pd.DataFrame(years)
    L.save(years.round(1), "c5_per_year.csv")

    spread = []
    sources = {m: L.seed_files(m) for m in models[2:]}
    sources[L.BAG] = [L.bag_file(s) for s in range(1, 21)]
    for m, files in sources.items():
        preds = [sc.align(f) for f in files]
        for k in (1, 5):
            v = np.array([(sc.topk(p, k) - base[k]).mean() for p in preds])
            reported = delta[k][:, models.index(m)].mean()
            spread.append(
                dict(
                    model=m,
                    k=k,
                    reported=reported,
                    mean=v.mean(),
                    sd=v.std(ddof=1),
                    min=v.min(),
                    max=v.max(),
                    n_below_reported=int((v < reported).sum()),
                )
            )
    spread = pd.DataFrame(spread)
    L.save(spread.round(2), "c5_seed_spread.csv")

    # the 20 redraws pooled into one scorer, and agreement of recommendations
    pooled = np.mean([sc.align(L.bag_file(s)) for s in range(1, 21)], axis=0)
    for k in (1, 5):
        print(
            f"Linear bag, mean score of redraws 1-20: top-{k} delta {(sc.topk(pooled, k) - base[k]).mean():+.1f}"
        )
    pick = lambda s: np.array([i[np.argmax(s[i])] for i in sc.rows])
    main_pick = pick(scores[L.BAG])
    agree = [np.mean(pick(sc.align(L.bag_file(s))) == main_pick) for s in range(1, 21)]
    print(
        f"Linear bag: top-1 pick of seed 2026 equals redraw's pick in {np.mean(agree):.0%} of trials"
    )

    short = lambda m: (
        m
        if "/" not in m
        else "{1} {2} {rest}".format(*m.split("/")[:3], rest="/".join(m.split("/")[3:]))
    )
    for frame, name in [
        (ci, "bootstrap"),
        (vs_bag, "bag minus other"),
        (years, "per year"),
        (spread, "seed spread"),
    ]:
        f = frame.copy()
        col = "other" if "other" in f else "model"
        f[col] = f[col].map(short)
        print(f"\n== {name}")
        print(f.round(1).to_string(index=False))


if __name__ == "__main__":
    main()

"""Descriptive statistics of the dataset after preprocessing (reviewer R1.5).

Unit: one observation = one genotype in one trial (replications already averaged), for
the trials with a scenario, which are the rows the models use. Prints counts and, for
each variable that enters the models, the number of non-missing values, mean, SD, minimum,
median and maximum. Weather variables are monthly values (planting month M0 to M4), pooled
over observations and months. Genotype-history variables are built inside each fold and are
not listed.

Outputs (CSV never overwritten): reports/tables/descriptive_stats_<tag>.csv and
<tex-dir>/descriptive_stats.tex
Usage: python build_descriptive_table.py --tag 1 --tex-dir <manuscript>/figures
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

# (label, unit, columns pooled, decimals)
VARIABLES = [
    ("Yield", "kg ha$^{-1}$", ["yield_kg_ha"], 0),
    ("Yield gap (yield minus trial mean)", "kg ha$^{-1}$", ["yield_gap"], 0),
    ("Relative yield (yield / trial mean)", "ratio", ["yield_rel"], 2),
    ("Relative maturity", "RM units", ["rm"], 1),
    ("Planting date", "day of year", ["plant_doy"], 0),
    ("Latitude", "degrees", ["lat"], 2),
    ("Longitude", "degrees", ["lon"], 2),
    ("NCCPI, soybean", "index 0--100", ["nccpi3soy"], 1),
    ("NCCPI, all crops", "index 0--100", ["nccpi3all"], 1),
    ("NCCPI, corn", "index 0--100", ["nccpi3corn"], 1),
    ("Available water storage, 0--150 cm", "gSSURGO", ["aws0_150"], 0),
    ("Soil organic carbon, 0--20 cm", "gSSURGO", ["soc0_20"], 0),
    ("Monthly precipitation", "mm", [f"prcp_M{i}" for i in range(5)], 0),
    ("Monthly mean temperature", "$^\\circ$C", [f"tmean_M{i}" for i in range(5)], 1),
    ("Monthly minimum temperature", "$^\\circ$C", [f"tmin_M{i}" for i in range(5)], 1),
    ("Monthly maximum temperature", "$^\\circ$C", [f"tmax_M{i}" for i in range(5)], 1),
    ("Monthly minimum VPD", "hPa", [f"vpdmin_M{i}" for i in range(5)], 1),
    ("Monthly maximum VPD", "hPa", [f"vpdmax_M{i}" for i in range(5)], 1),
]


def summarise(d):
    rows = []
    for label, unit, cols, nd in VARIABLES:
        x = pd.concat([d[c] for c in cols]).to_numpy(float)
        ok = x[~np.isnan(x)]
        rows.append(
            dict(
                variable=label,
                unit=unit,
                n=len(ok),
                missing=int(len(x) - len(ok)),
                mean=ok.mean(),
                sd=ok.std(ddof=1),
                min=ok.min(),
                median=np.median(ok),
                max=ok.max(),
                decimals=nd,
            )
        )
    return pd.DataFrame(rows)


def counts(d):
    irr = d["irrigate"]
    return [
        ("Observations (genotype $\\times$ trial)", f"{len(d):,}"),
        ("Trials", f"{d['id_trial'].nunique():,}"),
        ("Locations", f"{d['id_loc'].nunique():,}"),
        ("States", f"{d['state_abbv'].nunique()}"),
        ("Genotypes", f"{d['product_brand'].nunique():,}"),
        ("Years", f"{d['year'].min()}--{d['year'].max()}"),
        ("Scenarios (region $\\times$ maturity group)", f"{d['scenario'].nunique()}"),
        (
            "Genotypes per trial, median (range)",
            f"{d.groupby('id_trial').size().median():.0f} "
            f"({d.groupby('id_trial').size().min()}--{d.groupby('id_trial').size().max()})",
        ),
        (
            "Irrigated / rainfed / unknown observations",
            f"{(irr == "1").mean() * 100:.0f}\\% / {(irr == "0").mean() * 100:.0f}\\% / "
            f"{(irr == "-1").mean() * 100:.0f}\\%",
        ),
    ]


def latex(stats, cnt, n_obs):
    body = "\\begin{tabular}{llrrrrrr}\n\\hline\n"
    for k, v in cnt:
        body += (
            f"\\multicolumn{{2}}{{l}}{{{k}}} & \\multicolumn{{6}}{{l}}{{{v}}} \\\\\n"
        )
    body += "\\hline\nVariable & Unit & $n$ & Mean & SD & Minimum & Median & Maximum \\\\\n\\hline\n"
    for _, r in stats.iterrows():
        nd = int(r["decimals"])
        body += (
            f"{r['variable']} & {r['unit']} & {int(r['n']):,} & {r['mean']:,.{nd}f} & "
            f"{r['sd']:,.{nd}f} & {r['min']:,.{nd}f} & {r['median']:,.{nd}f} & "
            f"{r['max']:,.{nd}f} \\\\\n".replace(",", "\\,")
        )
    body += "\\hline\n\\end{tabular}\n"
    cap = (
        "Descriptive statistics of the dataset after preprocessing. One observation is one genotype "
        "in one trial (yield replications averaged), for the trials assigned to a scenario. $n$ is "
        "the number of non-missing values; weather variables are monthly values from the planting "
        "month (M0) to four months after planting (M4), pooled over observations and months. VPD is "
        "vapour pressure deficit. NCCPI is the National Commodity Crop Productivity Index, and the "
        "two gSSURGO soil variables are given in the units of the database. Genotype-history "
        "variables are computed within each leave-one-year-out fold and are not listed."
    )
    return (
        f"\\begin{{table}}[htbp]\n\\centering\n\\caption{{\\rev{{{cap}}}}}\n"
        "\\label{tab:descriptive_stats}\n\\scriptsize\n\\renewcommand{\\arraystretch}{1.1}\n"
        f"\\begin{{adjustbox}}{{max width=\\textwidth}}\n{body}\\end{{adjustbox}}\n\\end{{table}}\n"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--tex-dir", required=True)
    args = ap.parse_args()
    out = os.path.join(C.TABLES, f"descriptive_stats_{args.tag}.csv")
    assert not os.path.exists(out), f"exists: {out}"
    df, _, _ = C.load_data(verbose=False)
    d = df[df["scenario"].notna()]
    stats = summarise(d)
    stats.to_csv(out, index=False)
    with open(os.path.join(args.tex_dir, "descriptive_stats.tex"), "w") as fh:
        fh.write(latex(stats, counts(d), len(d)))
    pd.set_option("display.width", 200)
    print(stats.drop(columns="decimals").round(2).to_string(index=False))


if __name__ == "__main__":
    main()

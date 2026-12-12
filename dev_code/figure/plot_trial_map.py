"""Map of the trial locations by region, coloured by the role of the trial.

Replaces mets_map (plot_trial_map_gdm_regions in dev_code/models/MM_visualizations.py, which
coloured trials "Train Only" and "Train/Test"). Roles follow the revision: training only,
validation (15 to 19 seen genotypes) and testing (20 or more). Same region polygons and palette
as the original function. No model is run.

Output (new, never overwritten): reports/figures/<tag>/mets_map.(pdf|png)
Usage: python dev_code/figure/plot_trial_map.py --tag trial_map_1
"""

from __future__ import annotations

import argparse
import os
import sys

import geopandas as gpd
import pandas as pd
from plotnine import (
    aes,
    coord_fixed,
    element_text,
    geom_map,
    geom_point,
    ggplot,
    guide_legend,
    guides,
    labs,
    scale_color_manual,
    scale_fill_manual,
    theme,
    theme_void,
)
from shapely import Polygon

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "dev_code", "models_revised"))
sys.path.insert(0, os.path.join(REPO, "dev_code", "models_revised", "testing"))
import common as C  # noqa: E402
import pools  # noqa: E402

from dagtools.dagtools.boundaries.boundaries import (  # noqa: E402
    get_great_lakes,
    get_us_states,
)

GDM = "/depot/ciampitti/data/mandrini/seed_rec_article/data/gdm_regions/USA_Microregiones_Macro.shp"
PALETTE = [
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#CC79A7",
    "#D55E00",
    "#8C564B",
    "#F0E442",
    "#000000",
    "#999999",
]
ACRONYMS = {
    "Central Corn Belt": "CCB",
    "Central Plains": "CP",
    "Deep South": "DS",
    "East Coast": "EC",
    "Eastern Corn Belt": "ECB",
    "Great Lakes": "GL",
    "Mid South": "MS",
    "Northern Corn Belt": "NCB",
    "Northern Plains": "NP",
}
ROLES = ["Training only", "Validation", "Testing"]
ROLE_COLORS = ["#7f7f7f", "#1f77b4", "#d62728"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    out = os.path.join(REPO, "reports", "figures", args.tag)
    os.makedirs(out)

    df, val_pool, _ = C.load_data(verbose=False)
    test_ids = set(pools.pool(df, val_pool, "testing")["id_trial"])
    val_ids = set(val_pool["id_trial"])
    # 5 trials (282 rows) lie outside the GDM regions and have no scenario: not analysed
    df = df[df["scenario"].notna()]
    trials = df.drop_duplicates("id_trial")[
        ["id_trial", "lon", "lat", "state_abbv"]
    ].copy()
    trials["role"] = [
        (
            "Testing"
            if t in test_ids
            else "Validation" if t in val_ids else "Training only"
        )
        for t in trials["id_trial"]
    ]
    trials["role"] = pd.Categorical(trials["role"], categories=ROLES)
    print(trials["role"].value_counts().to_string(), flush=True)

    gdf = gpd.GeoDataFrame(
        trials,
        geometry=gpd.points_from_xy(trials.lon, trials.lat),
        crs=4326,
    ).to_crs("epsg:5070")
    gdf["lon"], gdf["lat"] = gdf.geometry.x, gdf.geometry.y

    states = get_us_states(coterminous=True).to_crs("epsg:5070")
    states = states.rename({"name_abbv": "state_abbv"}, axis=1)
    lakes = get_great_lakes(coterminous=True).to_crs("epsg:5070")
    gdm = gpd.read_file(GDM)
    gdm.columns = gdm.columns.str.lower().str.replace(" ", "")
    gdm = gdm.rename({"macroregi": "gdm_region"}, axis=1).to_crs("epsg:5070")

    gdm["gdm_region"] = [f"{r} ({ACRONYMS[r]})" for r in gdm["gdm_region"]]

    counts = gdf.groupby("state_abbv").size()
    keep = set(counts[counts > 10].index) | {"FL", "TX", "ME"}
    left, bottom, right, top = states[states["state_abbv"].isin(keep)].total_bounds
    roi = gpd.GeoDataFrame(
        [1],
        geometry=[
            Polygon([(left, bottom), (right, bottom), (right, top), (left, top)])
        ],
        crs="epsg:5070",
    )
    states_roi = states.clip(roi)
    lakes_roi = lakes.clip(roi)
    lake_union = lakes_roi.unary_union
    states_roi["geometry"] = states_roi.geometry.apply(
        lambda g: g.difference(lake_union)
    )

    g = (
        ggplot()
        + geom_map(gdm, aes(fill="gdm_region"), alpha=0.4, color=None)
        + geom_map(states_roi, fill=None, color="black", size=0.3)
        + geom_point(gdf, aes(x="lon", y="lat", color="role"), alpha=1, size=1)
        + geom_map(lakes_roi, fill="#dbeeff", color="#5b8fd1", alpha=0.5, size=0.2)
        + coord_fixed()
        + scale_fill_manual(values=PALETTE)
        + scale_color_manual(values=ROLE_COLORS)
        + labs(fill="Region", color="Trial role", x="", y="")
        + theme_void()
        + guides(fill=guide_legend(nrow=3, order=1), color=guide_legend(order=2))
        + theme(
            dpi=300,
            figure_size=(6, 7.5),
            legend_position=(0.50, -0.15),
            legend_direction="vertical",
            legend_justification=(0.5, 0),
            legend_text=element_text(size=8),
            legend_title=element_text(size=9, ha="center", margin={"b": 5}),
            legend_box_spacing=0.0001,
        )
    )
    for ext in ("png", "pdf"):
        g.save(
            os.path.join(out, f"mets_map.{ext}"),
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.0,
        )
    print("wrote", out)


if __name__ == "__main__":
    main()

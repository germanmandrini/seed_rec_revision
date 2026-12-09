import sys
import pandas as pd
import numpy as np
import geopandas as gpd
import matplotlib.pyplot as plt
import seaborn as sns
from plotnine import *
from IPython.display import display
from shapely.geometry import Point, LineString, Polygon, MultiPolygon
from shapely.ops import linemerge, polygonize, unary_union, snap, voronoi_diagram
from scipy.spatial import Voronoi, voronoi_plot_2d
from sklearn.cluster import KMeans
import multiprocessing
from functools import partial
import itertools
import random

sys.path.append("/home/mandrini/repositories/")
from dagtools.dagtools.utils.plotting import *
from dagtools.dagtools.utils.gsheets import *

from dagtools.dagtools.boundaries import *
sys.path.insert(0, "/home/mandrini/repositories/seed_rec_revision_v2")
from dev_code.seeds_utils import get_sheet_id
from dev_code.data.A2_outliers import *
from dev_code.data.A3_visualization import (
    plot_yield_vs_ei,
)
from dev_code.data.nosheets import get_gsheets_connector, pd_to_gsheets

# Set folders
# sub_dir, crop = "article", "corn"
sub_dir, crop = "article", "soybeans"


def explore_irrigate(info_locs_gdf2):
    irr_df = (
        info_locs_gdf2.groupby("gdm_region")["irrigate"].value_counts().reset_index()
    )
    irr_wide = pd.pivot_table(irr_df, index="gdm_region", columns="irrigate")
    irr_map = {"-1": "irr_na", "0": "irr_no", "1": "irr_yes"}
    irr_wide.columns = [
        irr_map.get(str(col), str(col)) for col in irr_wide.columns.get_level_values(1)
    ]

    # Ensure all columns are present, fill missing with 0
    for col in ["irr_na", "irr_no", "irr_yes"]:
        if col not in irr_wide.columns:
            irr_wide[col] = 0

    irr_wide = irr_wide.sort_values("irr_yes", ascending=False).reset_index().fillna(0)

    irr_wide = set_col_order(
        irr_wide,
        col_order=[
            "gdm_region",
            "irr_yes",
            "irr_no",
            "irr_na",
        ],
    )

    return irr_wide


def irrigate_to_gsheets(irr_wide1, irr_wide2, gsheet_obj, sheet_id):
    irr_wide_df = pd.merge(
        irr_wide1, irr_wide2, on="gdm_region", suffixes=("_before", "_after")
    )

    range_id = "irrigation_state!I27"  # Tab
    clear_range_id = f"{range_id}:AJ50"  # Tab

    response = pd_to_gsheets(
        irr_wide_df,
        gsheet_obj,
        sheet_id,
        range_id,
        clear_sheet=True,
        clear_range_id=clear_range_id,
        chunk_size=3000,
        verbose=True,
    )


if __name__ == "__main__":
    # Get connector
    gsheet_obj = get_gsheets_connector()
    sheet_id = get_sheet_id(crop)

    # Load data
    trials_df2 = pd.read_parquet(
        f"/home/mandrini/repositories/seed_rec_revision_v2/data_work/data/{crop}/{sub_dir}/processed/trials_2.parquet",
    )

    info_locs_gdf2 = gpd.read_file(
        f"/home/mandrini/repositories/seed_rec_revision_v2/data_work/data/{crop}/{sub_dir}/processed/info_locs_2.gpkg",
    )

    trials_df2 = add_locs_info_to_trials(trials_df2, info_locs_gdf2)

    irr_wide1 = explore_irrigate(info_locs_gdf2)

    trials_df3, info_locs_gdf2 = fix_irrigate1(
        trials_df2.copy(), info_locs_gdf2.copy(), crop
    )

    # GDM Rule: PRYT, TEST, RETEST PARA MDS es Irrigated, el resto todo es no irrigated. Probemos asi, pero tengo que validar para estar seguro
    # info_locs_gdf2.loc[
    #     (info_locs_gdf2["gdm_region"] == "Mid South MDS")
    #     & (info_locs_gdf2["irrigate"] == "-1"),
    #     "irrigate",
    # ] = "1"
    # info_locs_gdf2.loc[
    #     (info_locs_gdf2["gdm_region"] != "Mid South MDS")
    #     & (info_locs_gdf2["irrigate"] == "-1"),
    #     "irrigate",
    # ] = "0"

    irr_wide2 = explore_irrigate(info_locs_gdf2)

    irrigate_to_gsheets(irr_wide1, irr_wide2, gsheet_obj, sheet_id)

    # trials_df3, info_locs_gdf2b = fix_irrigate2(trials_df2.copy(), info_locs_gdf2.copy(), crop)

    info_locs_gdf2.groupby("source_name")["irrigate"].value_counts()

    trials_df2 = add_residuals(trials_df2)

    plot_yield_gap_by_source(trials_df2)

    plot_product_count(trials_df2, gsheet_obj, sheet_id, crop, sub_dir)

    # --------------------------------------------------------------------------------
    # OUTLIERS
    trials_df3 = trials_df2.copy()
    limits_rule = [0.4, 1.4]
    trials_df3 = mark_outliers_trial_rel(trials_df3, crop, sub_dir, limits_rule)
    limits_rule = [-0.4, 0.4]
    trials_df3 = mark_outliers_product_rel(trials_df3, crop, sub_dir, limits_rule)
    trials_df3 = mark_outliers_final(trials_df3, crop, sub_dir)

    # --------------------------------------------------------------------------------
    # Generate and show the confusion matrix plot
    plot_confusion_matrix(trials_df3, crop, sub_dir)
    # plot_yield_vs_moisture(trials_df3, crop, sub_dir)

    # Recalculate residuals w/o outliers --------------
    trials_df3 = trials_df3.loc[trials_df3["flag_outlier_both"] == 0].copy()

    # Flag low count trials. We don't trust the residuals in these cases
    trials_df3 = flag_low_count(trials_df3)
    # Drop low count trials
    trials_df3 = trials_df3.loc[trials_df3["flag_low_cnt"] == 0].copy()

    # Recalculate residuals residuals for only time
    trials_df3 = add_residuals(trials_df3)

    # Inspect locations ei ----------------------------
    ei_limits_dict = {"corn": [1000, 20000], "soybeans": [1000, 7500]}
    ei_limits = ei_limits_dict[crop]

    plot_yield_vs_ei(
        trials_df3,
        sub_dir,
        crop,
        ei_limits=ei_limits,
        save_plot=True,
        label_extreme_locs=False,
    )
    # Delete outliers
    trials_df3["ei_kg_ha"].max()
    trials_df3["ei_kg_ha"].min()
    trials_df3 = trials_df3.loc[
        trials_df3["ei_kg_ha"].between(ei_limits[0], ei_limits[1])
    ].copy()

    # Save datasets --------------
    filter_and_save_datasets(trials_df3, info_locs_gdf2, crop, sub_dir)

    # Check it out
    trials_df3 = pd.read_parquet(
        f"/home/mandrini/repositories/seed_rec_revision_v2/data_work/data/{crop}/{sub_dir}/processed/trials_3.parquet",
    )

import os
import shutil
import sys
import time
import random
import pandas as pd
import numpy as np
import geopandas as gpd
import matplotlib.pyplot as plt
import seaborn as sns
from plotnine import *
from shapely import Polygon
from IPython.display import display
import catboost as cb
import re
import itertools
import sklearn
from sklearn.linear_model import Ridge, Lasso
import multiprocessing
from functools import partial
from scipy.stats import pearsonr
from functools import reduce


sklearn.set_config(display="diagram")

sys.path.append("/home/mandrini/repositories/")
from dagtools.dagtools.utils.plotting import *
from dagtools.dagtools.utils.gsheets import *
from dagtools.dagtools.boundaries.boundaries import *
from ds_utils.utils import (
    plot_feature_importances,
    check_and_make_directory,
    delete_parquet_files,
)
from ds_utils.logging import get_logger
# from seed_rec_ui.ui_utils import load_parameters
from seed_rec_article.dev_code.seeds_utils import get_sheet_id, get_gdm_regions

# from dagtools.dagtools.boundaries import *
logger = get_logger(__name__)

sys.path.append("/home/mandrini/repositories/seed_rec_article/dev_code/")
from seeds_utils import get_feat_cols, concatenate_elements
from models.A1_modeling_utils import *

# Load spatial data
# states_gdf = get_us_states(coterminous=True).to_crs("epsg:5070")
# lakes_gdf = get_great_lakes(coterminous=True).to_crs("epsg:5070")
pd.set_option("display.max_columns", 500)
# --------------------------------------------------------------
from datetime import datetime

today_date = datetime.now().strftime("%Y%m%d")
print(f"Today is {today_date}!")

# --------------------------------------------------------------
# crop, irrigate = "corn", 0
# crop, irrigate = "corn", 1
crop  = "soybeans"
# crop, irrigate = "soybeans", 1
sub_dir = "article"

update = True
process_type = "loyo"
# --------------------------------------------------------------
# Get connector
# gsheet_obj = None
gsheet_obj = get_gsheets_connector()
sheet_id = get_sheet_id(crop)

# --------------------------------------------------------------
num_attribs_all, feat_dict, features_agg_df = load_features(
    crop=crop,
    sub_dir=sub_dir,
    process_type=process_type,
    gsheet_obj=gsheet_obj,
    sheet_id=sheet_id,
    update=update,
)

# ========================================================================================
# Get Benchmark Performance
rm_ranking_df, benchmark_rec_df, model_recs_all_df, methods_sum_df = compare_benchmarks(
    features_agg_df, crop, sub_dir, update=update
)

preds_agg_filt_df = filter_preds(features_agg_df)
preds_agg_filt_df["scn_selected"].value_counts()
preds_agg_filt_df["seen"].value_counts()
locs_testing_ls = preds_agg_filt_df["id_trial"].unique()

info_locs_df = features_agg_df.loc[:, ["state_abbv","id_trial", "year", "lat", "lon"]].drop_duplicates()
# info_locs_df = features_agg_df.loc[(features_agg_df["scn_selected"] == 1) & (features_agg_df["seen"] == 1), ["state_abbv","id_trial", "year", "lat", "lon"]].drop_duplicates()
# info_locs_df = preds_agg_filt_df[["state_abbv","id_trial", "year", "lat", "lon"]].drop_duplicates()

info_locs_df["set"] = np.where(info_locs_df["id_trial"].isin(locs_testing_ls), "Train/Test", "Train Only")

def models_performance_to_gsheet():
    range_id, clear_end = f"res_tables!A10", "J20"
    response = pd_to_gsheets(
            methods_sum_df,
            gsheet_obj,
            sheet_id,
            range_id,
            clear_sheet=True,
            clear_range_id=f"{range_id}:{clear_end}",
            chunk_size=3000,
            verbose=True,
        )


def plot_trial_map_gdm_regions(info_locs_df, sub_dir, crop):
    info_locs_gdf = gpd.GeoDataFrame(
        info_locs_df,
        geometry=gpd.points_from_xy(info_locs_df.lon, info_locs_df.lat),
        crs=4326,
    )

    # Load spatial data
    states_gdf = (
        get_us_states(coterminous=True)
        .to_crs("epsg:5070")
        .rename({"name_abbv": "state_abbv"}, axis=1)
    )
    lakes_gdf = get_great_lakes(coterminous=True).to_crs("epsg:5070")
    gdm_gdf = get_gdm_regions()

    states_sum = (
        info_locs_gdf.groupby(["state_abbv"])
        .agg(count=("id_trial", "count"))
        .reset_index()
    )

    states_ls = states_sum.loc[states_sum["count"] > 10, "state_abbv"].tolist()
    states_ls = set(states_ls+["FL", "TX", "ME"]) #Add florida and texas so it looks better
    states_sel = states_gdf.loc[states_gdf["state_abbv"].isin(states_ls)]
    # -------------------------------------------
    # Create a ROI to clip maps

    # Order always  (x,y)= 3,2
    #                      0,1

    # Automatic:
    left, bottom, right, top = states_sel.total_bounds
    # Manual:
    # left, bottom, right, top = -450000, 1510000, 1330000, 2880646

    roi = Polygon(
        [
            (left, bottom),
            (right, bottom),
            (right, top),
            (left, top),
            (left, bottom),
        ]
    )

    roi_gdf = gpd.GeoDataFrame([1], geometry=[roi], crs="epsg:5070")

    states_roi = states_gdf.clip(roi_gdf)

    lakes_roi = lakes_gdf.clip(roi_gdf)

    states_roi["geometry"] = states_roi.geometry.apply(
        lambda geom: geom.difference(lakes_roi.unary_union)
    )

    # rm_roi = rm_gdf.clip(roi_gdf)
    # rm_roi = rm_roi.loc[rm_roi["geometry"].area.round(1) / 1e10 > 0.2]

    locs_year_gdf = info_locs_gdf.to_crs("epsg:5070")
    locs_year_gdf["geometry"] = locs_year_gdf["geometry"].centroid
    # Add coordinates in 5070
    locs_year_gdf["lat"] = locs_year_gdf["geometry"].y
    locs_year_gdf["lon"] = locs_year_gdf["geometry"].x
    base_size = 11
    half_line = 1
    region_palette = [
                "#0072B2",  # blue
                "#E69F00",  # orange
                "#009E73",  # green
                "#CC79A7",  # purple
                "#D55E00",  # vermillion
                "#8C564B",  # brown
                "#F0E442",  # yellow
                "#000000",  # black
                "#999999",  # gray
            ]
    
    # One Map with locs per year---------------------
    

    g = (
        ggplot()
        + geom_map(gdm_gdf, aes(fill="gdm_region"), alpha=0.4, color=None)
        + geom_map(states_roi, fill=None, color="black", size=0.3)
        + geom_point(
            locs_year_gdf,
            aes(x="lon", y="lat", color="set"),
            alpha=1,
            size=1,
        )
        # + geom_map(lakes_roi, fill="lightgrey")
        + geom_map(
            lakes_roi,
            fill="#dbeeff",
            color="#5b8fd1",
            alpha=0.5,
            size=0.2,
        )
        + coord_fixed()
        + scale_fill_manual(values=region_palette)
        + scale_color_manual(values=[DAG_RED, DAG_GREEN])
        + labs(
            fill="Region",
            color="Trial Type",  # The title
            x="",
            y="",
        )
        + theme_void()
        + guides(
            fill=guide_legend(nrow=3, order=1),
            color=guide_legend(order=2) 
        )
        + theme(
            dpi=300,
           figure_size=(6, 7.5), # w, h
            # Keep legends at bottom
            legend_position=(0.50, -0.15),

            legend_direction="vertical",
            legend_justification=(0.5, 0),

            legend_text=element_text(size=8),
            legend_title=element_text(
                size=9,
                ha="center",
                margin={"b": 5},
            ),

            legend_box_spacing=0.0001,
        )
    )
    display(g)

    g.save(
        f"/depot/ciampitti/data/mandrini/seed_rec_article/figures/{crop}/{sub_dir}/mets_map.png",
        dpi=300,
            bbox_inches="tight",
    pad_inches=0.0
        
    )

    g.save(
        f"/depot/ciampitti/data/mandrini/seed_rec_article/figures/{crop}/{sub_dir}/mets_map.pdf",
        dpi=300,
            bbox_inches="tight",
    pad_inches=0.0
    )


def make_region_summary_table(features_agg_df):
    rm_sum = (features_agg_df.groupby(["gdm_region_abbv", "maturity","rm_group"])
        .agg(
            yield_gap=("yield_gap", "mean"),  
            rm_mean=("rm", "mean"),
            n=("id_trial", "count"),        
        )
        .sort_values(["gdm_region_abbv", "rm_mean"])
        .reset_index()
    )
    rm_sum = rm_sum.loc[rm_sum["n"]>50].reset_index(drop=True)
    display(rm_sum)

    sum1 = (features_agg_df.groupby(["gdm_region_abbv", "maturity"])
        .agg(
            rm_min=("rm", "min"),
            rm_max=("rm", "max"),
            trials_tot_cnt = ("id_trial", "nunique"),
            years_nunique=("year", "nunique"),            
        )
        .reset_index()
    )
    # display(sum1)


    sum2 = (preds_agg_filt_df.groupby(["gdm_region_abbv", "maturity"])
        .agg(
            trial_test_cnt = ("id_trial", "nunique"),
            # seen=("seen", "sum"),
            # reps_cnt=("product_brand", "count"),
            # products_nunique_seen=(
            #     "product_brand",
            #     lambda x: x[features_agg_df["seen"] == 1].nunique(),
            # ),
            
        )
        .reset_index()
    )
    # display(sum2)
    

    sum3a = (features_agg_df.groupby(["gdm_region_abbv", "maturity", "id_trial"])
        .agg(
            products_nunique =("product_brand", "count"),
            products_nunique_seen=(
                "product_brand",
                lambda x: x[features_agg_df["seen"] == 1].nunique(),
            ),
        )
        .reset_index()
    )
    sum3b = (sum3a.groupby(["gdm_region_abbv", "maturity"])
        .agg(
            products_nunique_avg_trial =("products_nunique", "mean"),
            # products_nunique_seen_avg_trial =("products_nunique_seen", "mean"),
        )
        .reset_index()
    )
    # display(sum3b)

    testing_trial_cnt = len(preds_agg_filt_df["id_trial"].unique())
    final_seen_product_cnt = len(preds_agg_filt_df["product_brand"].unique())
    print(f"testing_trial_cnt: {testing_trial_cnt}, final_seen_product_cnt: {final_seen_product_cnt}")

    sum4a = (preds_agg_filt_df.groupby(["gdm_region_abbv", "maturity", "id_trial"])
        .agg(
            products_nunique =("product_brand", "count"),
            products_nunique_seen=(
                "product_brand",
                lambda x: x[preds_agg_filt_df["seen"] == 1].nunique(),
            ),
        )
        .reset_index()
    )
    sum4b = (sum4a.groupby(["gdm_region_abbv", "maturity"])
        .agg(
            products_nunique_avg_test_trial =("products_nunique", "mean"),
            # products_nunique_seen_avg_trial =("products_nunique_seen", "mean"),
        )
        .reset_index()
    )
    # display(sum4b)

    
    dfs = [sum1, sum2, sum3b, sum4b]

    wide_df = reduce(
        lambda left, right: pd.merge(left, right, on=["gdm_region_abbv", "maturity"], how="outer"),
        dfs
    )

    cols_round = ['products_nunique_avg_trial',
       'products_nunique_avg_test_trial']
    wide_df[cols_round] = wide_df[cols_round].fillna(0).astype(int)

    cols_int = ['trials_tot_cnt', 'trial_test_cnt', 'years_nunique']
    wide_df[cols_int] = wide_df[cols_int].fillna(0).astype(int)

    wide_df["maturity"] = wide_df["maturity"].str.title()

    cols_clip = ["rm_min", "rm_max"]
    wide_df[cols_clip] = wide_df[cols_clip].round(1).clip(lower=0)

    wide_df["rm"] = wide_df.apply(lambda row: f"{row['rm_min']:.2f} - {row['rm_max']:.2f}", axis=1)

    cols_order = ['gdm_region_abbv', 'maturity', 'rm', 'trials_tot_cnt',
       'trial_test_cnt',  'years_nunique', 'products_nunique_avg_trial',
       'products_nunique_avg_test_trial']

    wide_df = wide_df[cols_order]
    display(wide_df)

    range_id = "mm_tables!B25"  # Tab
    clear_range_id = f"{range_id}:H45"
    response = pd_to_gsheets(
        wide_df,
        gsheet_obj,
        sheet_id,
        range_id,
        clear_sheet=True,
        clear_range_id=clear_range_id,
        chunk_size=3000,
        verbose=True,
    )
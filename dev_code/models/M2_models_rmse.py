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

sklearn.set_config(display="diagram")

sys.path.append("/home/mandrini/repositories/")
from dagtools.dagtools.utils.plotting import *
from dagtools.dagtools.utils.gsheets import *
from ds_utils.utils import (
    plot_feature_importances,
    check_and_make_directory,
    delete_parquet_files,
)
from ds_utils.logging import get_logger
# from seed_rec_ui.ui_utils import load_parameters
from seed_rec_article.dev_code.seeds_utils import get_sheet_id

# from dagtools.dagtools.boundaries import *
logger = get_logger(__name__)

sys.path.append("/home/mandrini/repositories/seed_rec_article/dev_code/")
from seeds_utils import get_feat_cols, concatenate_elements
from models.A1_modeling_utils import *
from sklearn.metrics import root_mean_squared_error, r2_score

from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# sys.path.append("/home/mandrini/repositories/ds_utils/")
# from boundaries import get_us_states, get_great_lakes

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

update = False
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

num_attribs_static = list(
    set(["rm", "pack"] + feat_dict["spatial"] + feat_dict["mgmt"] + feat_dict["soil"])
)

# ========================================================================================
# Get Benchmark Performance
rm_ranking_df, benchmark_rec_df, model_recs_all_df, methods_sum_df = compare_benchmarks(
    features_agg_df, crop, sub_dir, update=update
)


# Sklearn Preparation---------------------------------------------------------------
(
    num_pipeline_median,
    num_pipeline_median_poly,
    cat_pipeline_onehot,
    cat_pipeline_ordinal,
) = get_preprocessing_pipelines()

# --------------------------------------------------------------
# Test Catboost
# dir_path = f"/depot/ciampitti/data/mandrini/seed_rec_article/data/tmp/test_loop/{sub_dir}/"
# dir_path = f"/usr/local/tmp/test_loop/{crop}/{sub_dir}_{irrigate}" # Local
dir_path = f"/usr/local/data_science_purdue/tmp/test_loop/{sub_dir}"  # One Drive


def model_test_loop(crop, sub_dir, dir_path):
    # delete_parquet_files(dir_path)
    sklearn_mod = False
    show_plot = False

    # Prepare loop ------------------------------------------------------
    if sklearn_mod:
        model_str = "RFordinal"
    else:
        model_str = "catboost"

    # fmt:off
    num_feature_ls = [
        # rm_zone as numeric
        # ["rm", "rm_zone", "nccpi3corn"],
        # ["rm", "rm_zone", "aws0_150"],
        # ["rm", "rm_zone", "soc0_20"],
        # ["rm", "rm_zone", "aws0_150", "nccpi3corn"],
        # ["rm", "rm_zone", "aws0_150", "nccpi3corn", "soc0_20"],
        # # no latlon, the rm zone and state should be enough
        # ["rm", "nccpi3corn"],
        # ["rm", "aws0_150"],
        # ["rm", "soc0_20"],
        # ["rm", "aws0_150", "nccpi3corn"],
        # ["rm", "aws0_150", "nccpi3corn", "soc0_20"],
        # # ["rm", "aws0_150", "plant_doy"],
        # # ["rm", "aws0_150", "plant_doy", "nccpi3corn"],
        # # ["rm", "nccpi3corn", "aws0_150", "tmean_M4", "srad_sum_M1_4"],
        # # latlon is meant as a replacement of rm_zone x state
        # ["rm", "lat", "lon", "nccpi3corn"],
        # ["rm", "lat", "lon", "aws0_150"],
        # ["rm", "lat", "lon", "soc0_20"],
        # # ["rm", "lat", "lon", "plant_doy"],
        # ["rm", "lat", "lon", "aws0_150", "nccpi3corn"],
        # ["rm", "lat", "lon", "aws0_150", "soc0_20"],
        # # ["rm", "lat", "lon", "plant_doy", "aws0_150"],
        # ["rm", "lat", "lon", "aws0_150", "nccpi3corn", "soc0_20"],
        ['rm_zone', 'rm', 'plant_doy', 'lat', 'lon'],
        ['rm_zone', 'rm', 'plant_doy', 'lat', 'lon', 'soc0_20'],
        ['rm_zone', 'rm', 'plant_doy', 'lat', 'lon', 'nccpi3soy'],
        ['rm_zone', 'rm', 'plant_doy', 'lat', 'lon', 'soc0_20', 'aws0_150'],
        ['rm_zone', 'rm', 'plant_doy', 'lat', 'lon', 'soc0_20', 'aws0_150', 'nccpi3soy'],
        ['rm', 'plant_doy', 'lat', 'lon'],
        ['rm', 'plant_doy', 'lat', 'lon', 'soc0_20'],
        ['rm', 'plant_doy', 'lat', 'lon', 'nccpi3soy'],
        ['rm', 'plant_doy', 'lat', 'lon', 'soc0_20', 'aws0_150'],
        ['rm', 'plant_doy', 'lat', 'lon', 'soc0_20', 'aws0_150', 'nccpi3soy'],
        # Yearly 1
        ['rm', 'prcp_M3', 'vpdmin_M2', 'tmean_M2', 'vpdmin_M1', 'prcp_M0', 'aws0_150', 'prcp_M2', 'vpdmin_M0', 'prcp_M1_4'], # Feat Importance Avg Years RMSE
        ['lat', 'tmin_M2', 'vpdmin_M0', 'vpdmin_M4', 'vpdmax_M2', 'vpdmax_M4', 'tmean_M4', 'prcp_M3', 'prcp_M0', 'vpdmin_M3'], # Feat Imp Ranker YetiRank
        ['rm', 'lat', 'tmax_M1', 'prcp_M0', 'nccpi3soy', 'vpdmin_M1', 'aws0_150', 'prcp_M1', 'tmean_M2', 'lon'],# Feat Imp Ranker QueryRMSE
        # ["rm", "lat", "lon", "aws0_150", "tmean_M4"],
        # Yearly Combinations
        # ["rm", "lat", "lon", "aws0_150", "nccpi3corn", "tmean_M4"],
        # ["rm", "lat", "lon", "nccpi3corn", "tmean_M4", "srad_sum_M1_4"],
        # ["rm", "lat", "lon", "aws0_150", "tmean_M4", "srad_sum_M1_4"],
        # ["rm", "lat", "lon", "aws0_150", "nccpi3corn", "tmean_M4", "srad_sum_M1_4"],
        # ["rm", "lat", "lon", "nccpi3corn", "prcp_M1_4"],
        # ["rm", "lat", "lon", "aws0_150", "prcp_M1_4"],
        # ["rm", "lat", "lon", "aws0_150", "nccpi3corn", "prcp_M1_4"],
    ]
    # fmt:on
    y_var_ls = [
        "yield_gap",
        "yield_rel",
        "yield_kg_ha",
    ]  #  "yield_rank", "yield_loss",

    cat_features_ls = [
        ["product_brand"],
        ["product_brand", "rm_zone"],
        [
            "product_brand",
            "rm_zone",
            "pack",
        ],
        # ["product_brand", "state_abbv"],
        # ["product_brand", "state_abbv", "rm_zone"],
        ["product_brand", "brand_name", "state_abbv"],
        ["product_brand", "brand_name", "rm_zone"],
        ["product_brand", "brand_name"],
        ["product_brand", "pack", "state_abbv", "rm_zone"],
        ["product_brand", "pack", "brand_name", "state_abbv", "rm_zone"],
        # ["product_brand", "rm_zone", "state_abbv"],
    ]  # , ["product_brand", "rm_zone"]
    if sklearn_mod:
        loss_func_ls = ["squared_error", "absolute_error"]  # ,
    else:
        loss_func_ls = ["RMSE", "MAPE", "MAE", "YetiRank", "QueryRMSE"]
        # loss_func_ls = ["YetiRank", "QueryRMSE"]

    if sklearn_mod:
        cb_depth_ls = [None]
    else:

        cb_depth_ls = [None]  # 6, 8, 10, 12
        trees_ls = [None]  # 1000,2000,5000,

    agg_train_set_ls = [
        # "features",
        None,
    ]  #

    # Best ------------------------------------------------------
    if sklearn_mod:
        y_var, num_features, cat_features, loss_func, cb_depth = (
            "yield_gap",
            ["rm", "nccpi3corn"],
            ["product_brand"],
            "absolute_error",
            None,
        )
    else:
        (
            y_var,
            num_features,
            cat_features,
            loss_func,
            cb_depth,
            trees_cnt,
        ) = (
            "yield_gap",
            num_attribs_all,  # num_attribs_static, num_attribs_all,  # ["rm", "lat", "lon", "aws0_150", "nccpi3all"],
            [
                "product_brand",
                "pack",
                "brand_name",
                "state_abbv",
                "rm_zone",
                "irrigate",
            ],
            "YetiRank",
            6,
            500,
        )

    combinations = list(
        itertools.product(
            [model_str],
            y_var_ls,
            num_feature_ls,
            cat_features_ls,
            loss_func_ls,
            cb_depth_ls,
            trees_ls,
            [dir_path],
            [features_agg_df],
            [show_plot],
            [sub_dir],
            [sklearn_mod],
            [num_pipeline_median],
            [cat_pipeline_ordinal],
        )
    )
    print(len(combinations))

    random.shuffle(combinations)
    # combinations = random.sample(combinations, 100)
    if False:
        combination = [
            model_str,
            y_var,
            num_features,
            cat_features,
            loss_func,
            cb_depth,
            trees_cnt,
            dir_path,
            features_agg_df,
            show_plot,
            sub_dir,
            sklearn_mod,
            num_pipeline_median,
            cat_pipeline_ordinal,
        ]
        combination = combinations[15]
        # Start timing
        start_time = time.time()
        process_combination(combination)
        # End timing
        end_time = time.time()

        # Calculate elapsed time
        elapsed_time = end_time - start_time

        # Print elapsed time
        print(f"Elapsed time: {elapsed_time:.2f} seconds")

    seconds_per_run = 189 / 2 / 2
    processes_use = min(len(combinations), 2)
    estimated_min = len(combinations) / processes_use * seconds_per_run / 60
    # Print elapsed time
    print(f"Estimated {estimated_min:.2f} minutes to run")

    # print(multiprocessing.cpu_count())
    # Start timing
    start_time = time.time()
    if False:
        with multiprocessing.Pool(processes=processes_use) as pool:
            pool.map(process_combination, combinations)
    else:
        for combination in combinations:
            process_combination(combination)
    # Calculate elapsed time
    end_time = time.time()
    elapsed_time = end_time - start_time

    # Print elapsed time
    print(
        f"Elapsed time: {elapsed_time:.2f} seconds, at {elapsed_time/len(combinations)/processes_use:.2f}s per run"
    )


def explore_test_loop(dir_path):
    model_str = "catboost"
    # MODEL REC ---------------------------------------------
    model_rec_df = load_test_loop_files(
        dir_path, file_type="model_rec", test_only=False, model_str=model_str
    )

    # Add benchmark
    model_rec_paired_df = pd.merge(
        model_rec_df,
        benchmark_rec_df[["id_loc", "id_trial", "year", "yield_model"]].rename(
            {"yield_model": "yield_bench"}, axis=1
        ),
        on=["id_loc", "id_trial", "year"],
    )
    model_rec_paired_df["yield_diff"] = (
        model_rec_paired_df["yield_model"] - model_rec_paired_df["yield_bench"]
    )
    model_rec_paired_df["win"] = np.where(model_rec_paired_df["yield_diff"] > 0, 1, 0)
    model_rec_paired_df["tie"] = np.where(model_rec_paired_df["yield_diff"] == 0, 1, 0)
    model_rec_paired_df["loss"] = np.where(model_rec_paired_df["yield_diff"] < 0, 1, 0)

    # Get the Mean Yield for each method
    cols_grp3 = ["args_str"]
    model_sum_df = (
        model_rec_paired_df.groupby(cols_grp3)
        .agg(
            yield_model=("yield_model", "mean"),
            trial_cnt=("id_trial", "nunique"),
            yield_diff=("yield_diff", "mean"),
            win=("win", "sum"),
            tie=("tie", "sum"),
            loss=("loss", "sum"),
        )
        .sort_values("yield_model", ascending=False)
        .reset_index()
    )

    # Split args into individual columns
    cols_args = [
        "model",
        "num_features",
        "cat_features",
        "y_var",
        "loss_func",
        "depth",
        "trees",
    ]
    model_sum_df[cols_args] = model_sum_df["args_str"].str.split("+", expand=True)
    # model_sum_df.drop("args_str", axis=1, inplace=True)
    display(model_sum_df.head(15))

    # Explore
    # filter_v = {'features': 'rm-iacornsr', 'y_var': 'yield_gap', 'cat_features':'product_brand-rm_zone'}
    # model_sum_df.loc[(model_sum_df[list(filter_v)] == pd.Series(filter_v)).all(axis=1)]

    # ------------------------------------------------------------------------
    # RMSE ---------------------------------------------
    rmse_set_df = load_test_loop_files(
        dir_path, file_type="rmse_set", test_only=True, model_str=model_str
    )
    rmse_set_df[cols_args] = rmse_set_df["args_str"].str.split("+", expand=True)
    # # rmse_set_df.drop("args_str", axis=1, inplace=True)
    rmse_set_df.sort_values("rmse", ascending=True, inplace=True)
    rmse_set_df.groupby("y_var").head(1)

    # -------------------------------------------------------------------------------
    # Obs vs Pred For Lowest RMSE Model ---------------------------------------------
    plot_lowest_rmse_preds_vs_obs_fixed(rmse_set_df, dir_path, crop, irrigate, sub_dir)
    plot_lowest_rmse_preds_vs_obs_free(
        rmse_set_df, dir_path, crop, irrigate, sub_dir, cols_args
    )
    # ------------------------------------------------------------------------
    # METRICS
    # RMSE
    # rmse_set_df = load_test_loop_files(dir_path, file_type="rmse_set", test_only=False)
    # DEVIATION CORRELATION
    # Try the metric and see if it correlates well with performance
    # metrics_df = get_preds_metrics(dir_path, update=False, processes_use=2)
    metrics_df = load_test_loop_files(
        dir_path, file_type="metrics", test_only=False, model_str=model_str
    )
    metrics_df = pd.merge(metrics_df, model_sum_df)
    metrics_df = pd.merge(metrics_df, rmse_set_df[rmse_set_df["set"] == "test"])
    metrics_df["depth_num"] = pd.to_numeric(metrics_df["depth"], errors="coerce")
    metrics_df["trees_num"] = pd.to_numeric(metrics_df["trees"], errors="coerce")
    plot_metrics_vs_yield(metrics_df, crop, irrigate, sub_dir)

    response = pd_to_gsheets(
        metrics_df,
        gsheet_obj,
        sheet_id,
        range_id="sc_metrics!A2",
        clear_sheet=True,
        clear_range_id="sc_metrics!A2:V4000",
        chunk_size=3000,
        verbose=True,
    )

    metrics_df.loc[(metrics_df["loss_func"] == "YetiRank")]
    # ------------------------------------------------------------------------
    # Choose winner
    # The highest yielding model, that also has a good correlation dev and rank
    # This will make the model stable, as it is not randomly selecting the best product
    # it is also predicting well the ranking
    metrics_df.sort_values("yield_model", ascending=False, inplace=True)
    metrics_df.head(15)

    # best_model_df = metrics_df.loc[metrics_df["y_var"] != "yield_kg_ha"].copy()
    # best_model_df = best_model_df.loc[
    #     (best_model_df["corr_val_dev"] > best_model_df["corr_val_dev"].quantile(0.9))
    # ]
    # best_model_df = best_model_df.loc[
    #     (best_model_df["top_5_score"] > best_model_df["top_5_score"].quantile(0.9))
    # ]
    best_model_df = metrics_df.loc[
        (metrics_df["corr_rank_grp"] > metrics_df["corr_rank_grp"].quantile(0.9))
    ].copy()

    best_model_df.sort_values("corr_rank_grp", ascending=False, inplace=True)
    best_model_df.head(15)
    best_model_df["args_str"].iloc[0]
    "catboost+rm-lat-lon-aws0_150-nccpi3all+product_brand-rm_zone-state_abbv+yield_gap+RMSE+None+None+None"

    def explore_metrics(metrics_df):
        # Explore one factor effect on a metric---------------------------------------------------------------------------
        factor = "loss_func"  # y_var loss_func
        metric = "top_5_score"  # yield_model corr_rank_grp rmse top_5_score
        cols_index = [i for i in cols_args if i != factor]

        sum_df = pd.pivot_table(
            metrics_df,
            columns=factor,
            values=metric,
            index=cols_index,
        ).reset_index()
        sum_df = sum_df.dropna(subset=["yield_gap", "yield_loss"])
        (sum_df["yield_gap"] - sum_df["yield_loss"]).describe()

        # Explore individual effects (AGAIN with graphs) ------------------------------------------------------

        metrics_filt = metrics_df.loc[(metrics_df["y_var"] == "yield_gap")]
        chosen_str = "catboost\\+rm-lat-lon-aws0_150-nccpi3all\\+product_brand-rm_zone-state_abbv\\+yield_gap\\+RMSE"
        metrics_filt = metrics_df.loc[metrics_df["args_str"].str.contains(chosen_str)]

        g = (
            ggplot(
                metrics_filt,
                aes(x="rmse", y="yield_model", color="loss_func"),
            )
            + geom_point(size=1)
            + geom_smooth(se=False, color=DAG_GREEN)
            + scale_color_manual(values=DAG_palette)
            # + labs(
            #     x="RMSE",
            #     y="Mean Yield (kg/ha)",
            #     # color="",
            #     title="recommendation Performance vs. RMSE",
            # )
            # + facet_grid(".~loss_func", scales="free")
            + theme_ff()
            + theme(
                figure_size=[6, 3],
                # plot_title=element_text(margin={"b": 20}),  # Increase the bottom margin
                # axis_text_x=element_text(angle=45),
            )
        )
        display(g)

        metrics_filt = metrics_filt.loc[(metrics_filt["loss_func"] == "RMSE")]

        g = (
            ggplot(
                metrics_filt,
                aes(x="depth_num", y="corr_rank_grp"),
            )
            + geom_point(color=DAG_YELLOW, size=0.01)
            + geom_smooth(se=False, color=DAG_GREEN)
            # + labs(
            #     x="RMSE",
            #     y="Mean Yield (kg/ha)",
            #     # color="",
            #     title="recommendation Performance vs. RMSE",
            # )
            # + facet_grid(".~agg_train_set", scales="free")
            + theme_ff()
            + theme(
                figure_size=[6, 3],
                # plot_title=element_text(margin={"b": 20}),  # Increase the bottom margin
                # axis_text_x=element_text(angle=45),
            )
        )
        display(g)

        metrics_filt = metrics_filt.loc[(metrics_filt["depth_num"] == 6)]

        g = (
            ggplot(
                metrics_filt,
                aes(x="trees_num", y="corr_rank_grp"),
            )
            + geom_point(color=DAG_YELLOW, size=0.01)
            # + geom_smooth(se=False, color=DAG_GREEN)
            # + labs(
            #     x="RMSE",
            #     y="Mean Yield (kg/ha)",
            #     # color="",
            #     title="recommendation Performance vs. RMSE",
            # )
            # + facet_grid(".~agg_train_set", scales="free")
            + theme_ff()
            + theme(
                figure_size=[6, 3],
                # plot_title=element_text(margin={"b": 20}),  # Increase the bottom margin
                # axis_text_x=element_text(angle=45),
            )
        )
        display(g)

        metrics_filt = metrics_filt.loc[(metrics_filt["agg_train_set"] == "None")]

        metrics_filt.groupby(["features", "cat_features", "depth"])[
            "yield_model"
        ].mean().sort_values()

    # ------------------------------------------------------------------------
    # Pred vs Obs Deviation 1------------------------------------------------------
    """
    The benchmark says that a product will yield the average of the yield in the test set
    A model that is better will adjust that prediction, and instead of the average, will predict a value that
    when we sustract the average I call it "deviation". Here we compare the predicted and observed deviation.
    That shows if the "adjustments" are it the right direction or not.
    """

    chosen_runs = [
        "catboost+rm-lat-lon-nccpi3all+product_brand-rm_zone-state_abbv+yield_gap+MAE+None+8+2000",
    ]  # second best recommendation
    preds_df2 = load_test_loop_files(
        dir_path, file_type="preds", test_only=False, chosen_runs=chosen_runs
    )

    preds_sum = (
        preds_df2.groupby(["iteration", "product_brand", "set"])
        .agg(
            yield_obs=("yield_obs", "median"),
            # yield_obs=("yield_obs", "mean"),
            yield_pred=("yield_pred", "median"),
            # yield_pred=("yield_pred", "mean"),
        )
        .reset_index()
    )
    preds_sum.sort_values(
        ["iteration", "product_brand", "set"], ascending=[True, True, False]
    )

    preds_sum_wide = pd.pivot_table(
        preds_sum,
        index=["iteration", "product_brand"],
        columns=["set"],
        values=["yield_obs", "yield_pred"],
    ).reset_index()

    # # Flatten the MultiIndex columns
    preds_sum_wide.columns = (
        preds_sum_wide.columns.map("|".join).str.strip("|").str.replace("|", "_")
    )
    preds_sum_wide = preds_sum_wide.loc[~preds_sum_wide["yield_pred_test"].isna()]
    preds_sum_wide = preds_sum_wide[
        [
            "iteration",
            "product_brand",
            "yield_obs_train",
            "yield_pred_train",
            "yield_obs_test",
            "yield_pred_test",
        ]
    ]
    # This is the absolute prediction, that means that it is very affected by the
    # test set. The deviation is how the model adjusted from what it saw in the test set
    preds_sum_wide[preds_sum_wide["iteration"] == 1]
    ggplot(preds_sum_wide[preds_sum_wide["iteration"] == 1]) + geom_point(
        aes(x="yield_obs_train", y="yield_pred_test")
    )
    ggplot(preds_sum_wide[preds_sum_wide["iteration"] == 1]) + geom_point(
        aes(x="yield_obs_train", y="yield_pred_train")
    )

    preds_sum_wide2 = preds_sum_wide.copy()
    preds_sum_wide2["pred_dev"] = (
        preds_sum_wide2["yield_pred_test"] - preds_sum_wide2["yield_obs_train"]
    )
    preds_sum_wide2["obs_dev"] = (
        preds_sum_wide2["yield_obs_test"] - preds_sum_wide2["yield_obs_train"]
    )
    pearsonr(preds_sum_wide2["obs_dev"], preds_sum_wide2["pred_dev"])
    pearsonr(preds_sum_wide2["yield_obs_test"], preds_sum_wide2["yield_pred_test"])

    # plot_obs_vs_pred(preds_sum_wide2, x_var="obs_dev", y_var="pred_dev")

    g = (
        ggplot(preds_sum_wide2, aes(x="obs_dev", y="pred_dev"))
        + geom_point(color=DAG_YELLOW, size=0.05)
        + geom_smooth(color=DAG_GREEN, method="lm", se=False)
        + labs(
            x="Obs.  Yield Dev (Obs. Test - Obs. Mean Train)",
            y="Pred. Yield Dev (Pred. Test - Obs. Mean Train)",
            title="Relative Yield Deviations",
        )
        + theme_ff()
        + theme(
            figure_size=[6, 3],
            # plot_title=element_text(margin={"b": 20}),  # Increase the bottom margin
            # axis_text_x=element_text(angle=45),
        )
    )
    display(g)

    # ------------------------------------------------------------------------
    # RMSE for chosen products - Is the model good at predicting some products and that
    # is what makes good recs?)
    y_var = "yield_rel"
    chosen_runs = (
        model_sum_df.loc[model_sum_df["y_var"] == y_var]
        .head(1)  # Model with best recommendation
        .loc[:, "args_str"]
        .unique()
    )
    chosen_runs = [
        "rm-lat-iacornsr-prcp_M4+product_brand+yield_rel+MAE+None+3"
    ]  # best recommendation
    chosen_runs = [
        "catboost+rm-lat-iacornsr-prcp_M4-vp_mean_M2-prcp_M3-srad_sum_M3+product_brand-rm_zone+yield_rel+MAPE+None+6"
    ]  # second best recommendation
    preds_df2 = load_test_loop_files(
        dir_path, file_type="preds", test_only=False, chosen_runs=chosen_runs
    )

    # model_rec_df2 = load_test_loop_files(
    #     dir_path, file_type="model_rec", test_only=False, chosen_runs=chosen_runs
    # )
    model_rec_paired_df2 = model_rec_paired_df.loc[
        model_rec_paired_df["args_str"].isin(chosen_runs)
    ]

    paired_sum = get_product_summary(model_rec_paired_df2, preds_df2)
    display(paired_sum)

    # rmse_product_wide_df = pd.pivot_table(
    #     rmse_product_df, index="product_brand", columns="set"
    # ).reset_index()
    # # Flatten the MultiIndex columns
    # rmse_product_wide_df.columns = (
    #     rmse_product_wide_df.columns.map("|".join).str.strip("|").str.replace("|", "_")
    # )

    # Plot obs vs pred for remarkable products -----------------
    idx = preds_df2["product_brand"] == "beck_6374"  # dekalb_dkc6321
    product_df = preds_df2.loc[idx]
    product_df.loc[product_df["iteration"] == 37].groupby("set")["yield_obs"].describe()

    preds_df2.loc[
        (preds_df2["iteration"] == 1) & (preds_df2["product_brand"] == "dekalb_dkc6321")
    ]

    # Train Set
    plot_obs_vs_pred(
        product_df.loc[(product_df["set"] == "train")],
        x_var="yield_obs",
        y_var="yield_pred",
    )
    product_df.loc[(product_df["set"] == "train")].sort_values("yield_obs")

    # Test Set
    plot_obs_vs_pred(
        product_df.loc[(product_df["set"] == "test")],
        x_var="yield_obs",
        y_var="yield_pred",
    )

    product_df["yield_obs"].describe()

    rmse_product_df.loc[
        rmse_product_df["product_brand"].isin(model_rec_df2["product_brand"].unique())
    ]
    # ------------------------------------------------------------------------
    preds_sum = (
        preds_df2.groupby(["iteration", "product_brand", "set"])
        .agg(
            yield_obs_min=("yield_obs", "min"),
            yield_obs_25=("yield_obs", lambda x: x.quantile(0.25)),
            yield_obs_50=("yield_obs", "median"),
            yield_obs_75=("yield_obs", lambda x: x.quantile(0.75)),
            yield_obs_max=("yield_obs", "max"),
            yield_pred_min=("yield_pred", "min"),
            yield_pred_25=("yield_pred", lambda x: x.quantile(0.25)),
            yield_pred_50=("yield_pred", "median"),
            yield_pred_75=("yield_pred", lambda x: x.quantile(0.75)),
            yield_pred_max=("yield_pred", "max"),
        )
        .reset_index()
    )
    preds_sum.sort_values(
        ["iteration", "product_brand", "set"], ascending=[True, True, False]
    )
    preds_df2["yield_pred"].describe()
    (
        ggplot(
            preds_sum[preds_sum["set"] == "test"],
            aes(x="yield_obs_50", y="yield_pred_50"),
        )
        + geom_point()
        + geom_smooth()
    )

    # ANOTHER
    preds_sum_wide = pd.pivot_table(
        preds_sum,
        index=["iteration", "product_brand"],
        columns=["set"],
        values=["yield_obs_50", "yield_pred_50"],
    ).reset_index()

    # # Flatten the MultiIndex columns
    preds_sum_wide.columns = (
        preds_sum_wide.columns.map("|".join).str.strip("|").str.replace("|", "_")
    )
    preds_sum_wide = preds_sum_wide.loc[~preds_sum_wide["yield_pred_50_test"].isna()]
    preds_sum_wide = preds_sum_wide[
        [
            "iteration",
            "product_brand",
            "yield_obs_50_train",
            "yield_pred_50_train",
            "yield_obs_50_test",
            "yield_pred_50_test",
        ]
    ]
    preds_sum_wide[preds_sum_wide["iteration"] == 1]
    ggplot(preds_sum_wide[preds_sum_wide["iteration"] == 1]) + geom_point(
        aes(x="yield_obs_50_train", y="yield_pred_50_test")
    )
    ggplot(preds_sum_wide[preds_sum_wide["iteration"] == 1]) + geom_point(
        aes(x="yield_obs_50_train", y="yield_pred_50_train")
    )

    preds_sum_wide2 = preds_sum_wide.copy()
    preds_sum_wide2["pred_dev"] = (
        preds_sum_wide2["yield_pred_50_test"] - preds_sum_wide2["yield_obs_50_train"]
    )
    preds_sum_wide2["obs_dev"] = (
        preds_sum_wide2["yield_obs_50_test"] - preds_sum_wide2["yield_obs_50_train"]
    )
    pearsonr(preds_sum_wide2["obs_dev"], preds_sum_wide2["pred_dev"])
    pearsonr(
        preds_sum_wide2["yield_obs_50_test"], preds_sum_wide2["yield_pred_50_test"]
    )

    # plot_obs_vs_pred(preds_sum_wide2, x_var="obs_dev", y_var="pred_dev")

    g = (
        ggplot(preds_sum_wide2, aes(x="obs_dev", y="pred_dev"))
        + geom_point(color=DAG_YELLOW, size=0.05)
        + geom_smooth(color=DAG_GREEN, method="lowess")
        + labs(
            x="Obs.  Yield Dev (Obs. Test - Obs. Mean Train)",
            y="Pred. Yield Dev (Pred. Test - Obs. Mean Train)",
            title="Relative Yield Deviations",
        )
        + theme_ff()
        + theme(
            figure_size=[6, 3],
            # plot_title=element_text(margin={"b": 20}),  # Increase the bottom margin
            # axis_text_x=element_text(angle=45),
        )
    )
    display(g)

    g = (
        ggplot(preds_sum_wide2, aes(x="yield_obs_50_test", y="yield_pred_50_test"))
        + geom_point(color=DAG_YELLOW, size=0.05)
        + geom_smooth(color=DAG_GREEN, method="lowess")
        # + labs(
        #     x="Obs.  Yield Dev (Obs. Test - Obs. Mean Train)",
        #     y="Pred. Yield Dev (Pred. Test - Obs. Mean Train)",
        #     title="Relative Yield Deviations",
        # )
        + theme_ff()
        + theme(
            figure_size=[6, 3],
            # plot_title=element_text(margin={"b": 20}),  # Increase the bottom margin
            # axis_text_x=element_text(angle=45),
        )
    )
    display(g)

    # ------------------------------------------------------------------------
    # Get metrics ----------------------------------------------------
    rmse_product_df = (
        preds_df.groupby("product_brand")
        .apply(
            lambda group: pd.Series(
                {
                    "rmse": root_mean_squared_error(
                        group["yield_obs"], group["yield_pred"]
                    ),
                    "n": len(group),
                }
            ),
            include_groups=False,
        )
        .reset_index()
        .sort_values("rmse")
    )
    ggplot(rmse_product_df) + geom_point(aes(x="n", y="rmse"))

    idx_plot = preds_df["product_brand"].isin(
        rmse_product_df["product_brand"].head(5).unique()
    )
    plot_obs_vs_pred(
        preds_df.loc[idx_plot],
        x_var="yield_obs",
        y_var="yield_pred",
    )

    # rmse_set_df[cols_args] = rmse_set_df["args_str"].str.split("/", expand=True)
    # display(rmse_set_df.loc[rmse_set_df["set"] == "test"].groupby("y_var").head(5))
    # Explore individual effects ---------------------------------------------

    for factor in cols_args:
        sum = pd.pivot_table(
            rmse_set_df[
                (rmse_set_df["set"] == "test") & (rmse_set_df["y_var"] == "yield_rel")
            ],
            columns=factor,
            values="rmse",
            index="set",
        )

        index_cols = ["set"] + list(
            rmse_set_df.columns.intersection(cols_args).difference([factor])
        )
        pd.pivot_table(rmse_set_df, columns=factor, values="rmse", index=index_cols)
        display(sum)

    # Explore individual effects (AGAIN with graphs) ------------------------------------------------------

    metrics_filt = metrics_df.loc[(metrics_df["y_var"] == "yield_gap")]

    g = (
        ggplot(
            metrics_filt,
            aes(x="depth_num", y="corr_rank_grp"),
        )
        + geom_point(color=DAG_YELLOW, size=0.01)
        + geom_smooth(se=False, color=DAG_GREEN)
        # + labs(
        #     x="RMSE",
        #     y="Mean Yield (kg/ha)",
        #     # color="",
        #     title="recommendation Performance vs. RMSE",
        # )
        + facet_grid(".~loss_func", scales="free")
        + theme_ff()
        + theme(
            figure_size=[6, 3],
            # plot_title=element_text(margin={"b": 20}),  # Increase the bottom margin
            # axis_text_x=element_text(angle=45),
        )
    )
    display(g)

    metrics_filt = metrics_filt.loc[(metrics_filt["loss_func"] == "MAPE")]

    g = (
        ggplot(
            metrics_filt,
            aes(x="depth_num", y="yield_model"),
        )
        + geom_point(color=DAG_YELLOW, size=0.01)
        + geom_smooth(se=False, color=DAG_GREEN)
        # + labs(
        #     x="RMSE",
        #     y="Mean Yield (kg/ha)",
        #     # color="",
        #     title="recommendation Performance vs. RMSE",
        # )
        + facet_grid(".~agg_train_set", scales="free")
        + theme_ff()
        + theme(
            figure_size=[6, 3],
            # plot_title=element_text(margin={"b": 20}),  # Increase the bottom margin
            # axis_text_x=element_text(angle=45),
        )
    )
    display(g)

    g = (
        ggplot(
            metrics_filt,
            aes(x="trees", y="yield_model"),
        )
        + geom_point(color=DAG_YELLOW, size=0.01)
        + geom_smooth(se=False, color=DAG_GREEN)
        # + labs(
        #     x="RMSE",
        #     y="Mean Yield (kg/ha)",
        #     # color="",
        #     title="recommendation Performance vs. RMSE",
        # )
        + facet_grid(".~agg_train_set", scales="free")
        + theme_ff()
        + theme(
            figure_size=[6, 3],
            # plot_title=element_text(margin={"b": 20}),  # Increase the bottom margin
            # axis_text_x=element_text(angle=45),
        )
    )
    display(g)

    metrics_filt = metrics_filt.loc[(metrics_filt["agg_train_set"] == "None")]

    metrics_filt.groupby(["features", "cat_features", "depth"])[
        "yield_model"
    ].mean().sort_values()

    # Does RMSE testing decreases when RMSE training increases? ------------------------

    rmse_test_vs_train_df = pd.pivot_table(
        rmse_yield_df,
        index=["args_str", "y_var"],
        columns="set",
        values="rmse",
    ).reset_index()
    g = (
        ggplot(rmse_test_vs_train_df, aes(x="train", y="test"))
        + geom_point(color=DAG_YELLOW, size=0.01)
        + geom_smooth(se=False, color=DAG_GREEN)
        # + facet_grid(".~y_var", scales="free")
        + facet_wrap("~y_var", scales="free")
    )
    display(g)


# -------------------------------------------------------------------------------------------------
# EXTERNAL VALIDATION
# external_validation()

# --------------------------------------------------------------
# TRAIN AND SAVE MODEL


def preprocessing_implementation(features_agg_df):
    # Get seen materials using all years (instead of LOYO)
    preprocessed_df = features_agg_df.copy()
    preprocessed_df.drop("seen", axis=1, errors="ignore", inplace=True)
    seen_combinations1 = get_seen_combinations(
        preprocessed_df, process_type="implementation"
    )
    preprocessed_df = pd.merge(preprocessed_df, seen_combinations1, how="left")
    # Find materials seen on the last year only
    seen_combinations2 = preprocessed_df.loc[
        (preprocessed_df["year"] == preprocessed_df["year"].max())
        & (preprocessed_df["seen"] == 1),
        ["product_brand"],
    ].drop_duplicates()
    seen_combinations2["seen_final"] = 1
    # Make seen zero for materials not seen in the last year
    preprocessed_df = pd.merge(preprocessed_df, seen_combinations2, how="left")
    preprocessed_df.loc[preprocessed_df["seen_final"] != 1, "seen"] = 0
    preprocessed_df["seen"] = preprocessed_df["seen"].fillna(0)
    preprocessed_df.drop("seen_final", axis=1, errors="ignore", inplace=True)
    # Filter only seen materials
    preprocessed_df = preprocessed_df.loc[preprocessed_df["seen"] == 1].reset_index(
        drop=True
    )
    return preprocessed_df


def train_and_save_model(
    features_agg_df,
    gsheet_obj,
    sheet_id,
    sub_dir,
    irrigate,
):
    model_str = f"{crop}_{irrigate}"
    # Parameters ---------------------------------------------
    y_var, loss_func, num_features, cat_features = load_parameters(model_str)

    params_dict = {
        "loss_function": loss_func,
    }  # , "iterations": 2000, "depth": 6

    model_pip = cb.CatBoostRegressor(
        cat_features=cat_features,
        logging_level="Silent",
        allow_writing_files=False,
        **params_dict,
    )

    # Preprocess the dataframe
    preprocessed_df = preprocessing_implementation(features_agg_df)
    # file_name = f"/depot/ciampitti/data/mandrini/seed_rec_article/data/model_ui/{model_str}_preprocessed.parquet"
    # preprocessed_df.to_parquet(file_name)

    preprocessed_df[cat_features] = preprocessed_df[cat_features].astype(str)

    preprocessed_df["yield_obs"] = preprocessed_df[y_var].copy()

    if y_var != "yield_kg_ha":
        preprocessed_df.drop(y_var, axis=1, inplace=True, errors="ignore")

    model_pip.fit(
        X=preprocessed_df[cat_features + num_features],
        y=preprocessed_df["yield_obs"],
    )

    plot_feature_importances(model_pip)

    catalog_df = (
        preprocessed_df.loc[
            (preprocessed_df["scn_selected"] == 1) & (preprocessed_df["seen"] == 1),
            ["state_abbv", "rm_zone", "brand_name", "product_brand", "rm"],
        ]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    catalog_to_gsheet(catalog_df, gsheet_obj, sheet_id, sub_dir, irrigate)
    # --------------------------------
    logger.info(f"Saving files")
    file_name = f"/depot/ciampitti/data/mandrini/seed_rec_article/data/model_ui/{model_str}_model.cbm"
    model_pip.save_model(file_name, format="cbm")

    file_name = f"/depot/ciampitti/data/mandrini/seed_rec_article/data/model_ui/{model_str}_catalog.parquet"
    catalog_df.to_parquet(file_name)
    # --------------------------------
    # Simulate Ranking UI
    filter_v = {
        "state_abbv": "NE",
        "rm_zone": 111,
        # "product_brand": "pioneer_p1380"
    }
    # features_agg_df.loc[(features_agg_df[list(filter_v)] == pd.Series(filter_v)).all(axis=1), "rm_zone"].value_counts()

    cols_avg = [i for i in num_features if i not in filter_v.keys() and i not in ["rm"]]

    feat_filt = features_agg_df.loc[
        (features_agg_df[list(filter_v)] == pd.Series(filter_v)).all(axis=1),
    ]

    feat_filt_mean = (
        feat_filt.groupby(list(filter_v.keys()))[cols_avg].mean().reset_index()
    )

    # Expand to seen products
    cols_cat = feat_filt_mean.columns.intersection(cat_features)
    feat_filt_mean[cols_cat] = feat_filt_mean[cols_cat].astype(str)
    ranking_df = pd.merge(
        feat_filt_mean, catalog_df, how="left", on=["state_abbv", "rm_zone"]
    )

    # Make predictions ------------------------------
    ranking_df["nccpi3all"] = 120
    ranking_df["yield_pred"] = model_pip.predict(
        ranking_df[cat_features + num_features],
    )

    ranking_df["ranking"] = ranking_df["yield_pred"].rank(
        ascending=False, method="first"
    )

    cols_out = ["product_brand", "rm", "ranking", "state_abbv", "rm_zone"]
    cols_out = cols_out + list(ranking_df.columns.difference(cols_out))
    ranking_df = ranking_df[cols_out].sort_values("ranking").reset_index(drop=True)
    ranking_df.head(10)

    if False:
        ranking_df["brand_name"].value_counts()
        features_agg_df.loc[
            features_agg_df["brand_name"] == "duracrop", "source_name"
        ].value_counts()

        brand_df = (
            features_agg_df.groupby(["source_name", "brand_name"])["product_brand"]
            .nunique()
            .reset_index()
        )
        pd.pivot_table(brand_df, index="brand_name", columns="source_name")

        features_agg_df.loc[
            features_agg_df["source_name"] == "icpt", "brand_name"
        ].value_counts()

    # popular_hyb_df = (
    #     features_agg_df.groupby(["product_brand", "rm"])
    #     .agg(
    #         trial_cnt=("id_trial", "nunique"),
    #         yield_kg_ha=("yield_kg_ha", "mean"),
    #         rm_zone_cnt=("rm_zone", "nunique"),
    #     )
    #     .sort_values("trial_cnt", ascending=False)
    #     .reset_index()
    # )
    # popular_hyb_df = (
    #     popular_hyb_df.loc[popular_hyb_df["rm_zone_cnt"] == 3]
    #     .head(1)
    #     .reset_index(drop=True)
    # )
    # ------------------------------------------------------------------------------------------------
    # Show Some Model Corrected Graphs
    # popular_hyb_df = ranking_df.loc[ranking_df["brand_name"] == "duracrop"].head(1)

    col_exp = "nccpi3all"  # plant_doy nccpi3all aws0_150 lat
    popular_hyb_df = ranking_df.head(5).copy()

    train_filt = pd.merge(feat_filt, popular_hyb_df[["product_brand"]])
    exp_df = pd.DataFrame(
        {
            col_exp: np.linspace(
                train_filt[col_exp].min(), train_filt[col_exp].max(), 30
            )
        }  # quantile(0.1)
    )
    popular_hyb_df.drop(col_exp, axis=1, inplace=True, errors="ignore")
    toy_df = pd.merge(popular_hyb_df, exp_df, how="cross")

    toy_df["yield_pred"] = model_pip.predict(
        toy_df[cat_features + num_features],
    )

    (
        ggplot(aes(x=col_exp, color="product_brand"))
        + geom_line(toy_df, aes(y="yield_pred"))
        # + geom_point(train_filt, aes(y=y_var))
        # + facet_grid("~rm_zone")
        + labs(
            # title="Ranking by Year",
            # x="",
            y="Pred. Yield Gap (kg/ha)",
        )
        + theme_ff()
        + theme(legend_position="bottom")
    )
    # ------------------------------------------------------------------------------------------------
    # RM Recomendation
    rm_data_df = (
        feat_filt.groupby("rm")
        .agg(yield_gap=("yield_gap", "mean"), trials_cnt=("id_trial", "nunique"))
        .reset_index()
        .sort_values("rm", ascending=False)
    )
    rm_data_df = rm_data_df.loc[rm_data_df["trials_cnt"] > 5]

    (
        ggplot(aes(y="yield_gap", x="rm"))
        + geom_point(feat_filt, color=DAG_GREEN)
        + geom_line(rm_data_df, color=DAG_YELLOW, size=1)
        # + facet_grid("~rm_zone")
        + labs(
            # title="Ranking by Year",
            x="Material RM",
            y="Pred. Yield Gap (kg/ha)",
        )
        + scale_x_continuous(
            breaks=range(rm_data_df["rm"].min(), rm_data_df["rm"].max(), 5)
        )
        + theme_ff()
        + theme(legend_position="bottom")
    )

    # ------------------------------------------------------------------------------------------------
    # Product Observed Yield
    feat_filt.groupby("product_brand").agg(
        yield_gap=("yield_gap", "mean"), trials_cnt=("id_trial", "nunique")
    ).sort_values("yield_gap", ascending=False)


if False:
    plot_scatterplots_monthly(
        crop, irrigate, sub_dir, feat_dict, features_agg_df, by_rm_zone=True
    )
    plot_scatterplots_soil(
        crop, irrigate, sub_dir, feat_dict, features_agg_df, by_rm_zone=True
    )
    cb_feat_importance_training(features_agg_df, num_attribs_all, feat_dict)
    # --------------------------------------------------------------
    # TEMPORAL: Make predictions
    # --------------------------------------------------------------
    # Catboost Static Rainfed---------------------------------------------------------------

    params_dict = {
        "loss_function": "MAE",
    }  #  "iterations": 2000, "depth": 6

    preds_agg_df, model_rec_paired_df, methods_sum_df, metrics_year_df = pred_with_cb(
        methods_sum_df,
        benchmark_rec_df,
        y_var="yield_loss",
        cat_features=["product_brand", "rm_zone"],
        num_features=["rm", "lat", "lon", "aws0_150", "nccpi3all", "soc0_20"],
        features_agg_df=features_agg_df,
        feat_to_train_df=features_agg_df,
        aggregate_train_set=None,
        method_group_choice=["catboost", "-", "static"],
        params_dict=params_dict,
        num_feat_to_use=None,
        show_plot=False,
        sub_dir=sub_dir,
        early_stop=False,
    )

    root_mean_squared_error(preds_agg_df["yield_obs"], preds_agg_df["yield_pred"])

    if False:
        explore_performance()

    product_performance_df = get_product_summary(model_rec_paired_df, preds_agg_df)
    product_performance_to_gsheet(product_performance_df, gsheet_obj, sheet_id, sub_dir)

    # Final Model---------------------------------------------------------------
    model_str = f"{crop}_{irrigate}"
    # Parameters ---------------------------------------------
    y_var, loss_func, num_features, cat_features = load_parameters(model_str)

    params_dict = {
        "loss_function": loss_func,
    }  #  "iterations": 2000, "depth": 6

    preds_agg_df, model_rec_paired_df, methods_sum_df, metrics_year_df = pred_with_cb(
        methods_sum_df,
        benchmark_rec_df,
        y_var=y_var,
        cat_features=cat_features,
        num_features=num_features,
        features_agg_df=features_agg_df,
        feat_to_train_df=features_agg_df,
        aggregate_train_set=None,
        method_group_choice=["catboost", "-", "static"],
        params_dict=params_dict,
        num_feat_to_use=None,
        show_plot=False,
        sub_dir=sub_dir,
        early_stop=False,
    )

    root_mean_squared_error(preds_agg_df["yield_obs"], preds_agg_df["yield_pred"])

    if False:
        explore_performance()

    product_performance_df = get_product_summary(model_rec_paired_df, preds_agg_df)
    product_performance_to_gsheet(product_performance_df, gsheet_obj, sheet_id, sub_dir)
    # display(product_performance_df)

    # metrics_year_to_gsheets(metrics_year_df, gsheet_obj, sheet_id, sub_dir)

    # Catboost Yearly ---------------------------------------------------------------
    params_dict = {"loss_function": "MAPE", "iterations": 100, "depth": 6}

    preds_agg_df, model_rec_paired_df, methods_sum_df, metrics_year_df = pred_with_cb(
        methods_sum_df,
        benchmark_rec_df,
        y_var="yield_rel",
        cat_features=["product_brand", "state_abbv"],
        num_features=["rm", "lat", "lon", "nccpi3all", "prcp_M1_4"],
        features_agg_df=features_agg_df,
        feat_to_train_df=features_agg_df,
        aggregate_train_set="features",
        method_group_choice=["catboost", "-", "yearly"],
        params_dict=params_dict,
        check_var=False,
        num_feat_to_use=None,
        show_plot=False,
        sub_dir=sub_dir,
    )

    # Catboost Best Top 10 Score----------------------------------------------------------
    params_dict = {"loss_function": "RMSE", "iterations": 100, "depth": 3}

    preds_agg_df, model_rec_paired_df, methods_sum_df, metrics_year_df = pred_with_cb(
        methods_sum_df,
        benchmark_rec_df,
        y_var="yield_gap",
        cat_features=["product_brand", "rm_zone", "state_abbv"],
        num_features=["rm", "aws0_150", "nccpi3all"],
        features_agg_df=features_agg_df,
        feat_to_train_df=features_agg_df,
        aggregate_train_set="features",
        method_group_choice=["catboost", "-", "best_top_10"],
        params_dict=params_dict,
        check_var=False,
        num_feat_to_use=None,
        show_plot=True,
        sub_dir=sub_dir,
    )

    # Finlay ---------------------------------------------------------------
    methods_sum_df, metrics_year_df = get_recommendations_finlay(
        methods_sum_df,
        benchmark_rec_df,
        feat_to_train_df=features_df,
        features_agg_df=features_agg_df,
        rm_ranking_df=rm_ranking_df,
        sub_dir=sub_dir,
        aggregate_train_set=False,
        show_plot=False,
    )
    methods_to_gsheet(methods_sum_df, gsheet_obj, sheet_id, sub_dir)
    # Model ----------------------------------------------------------------
    model = RandomForestRegressor(
        random_state=42, criterion="absolute_error"
    )  # , n_jobs=-1, **params_dict)
    preprocessing_dummies_short = ColumnTransformer(
        [
            ("num", num_pipeline_median, ["rm", "iacornsr"]),
            ("cat", cat_pipeline_onehot, ["product_brand"]),
        ],
    )
    model_pip = make_pipeline(preprocessing_dummies_short, model)

    preds_agg_df, model_rec_paired_df, methods_sum_df, metrics_year_df = (
        pred_with_sklearn(
            model_pip,
            methods_sum_df,
            benchmark_rec_df,
            y_var="yield_gap",
            feat_to_train_df=features_agg_df.copy(),
            aggregate_train_set=False,
            method_group_choice=["rf", y_var, "dummies"],
            show_plot=False,
            save_imp_feat=False,
            sub_dir=sub_dir,
        )
    )
    # Model ----------------------------------------------------------------
    model = RandomForestRegressor(
        random_state=42, criterion="absolute_error"
    )  # , n_jobs=-1, **params_dict)
    preprocessing_ordinal_short = ColumnTransformer(
        [
            ("num", num_pipeline_median, ["rm", "iacornsr"]),
            ("cat", cat_pipeline_ordinal, ["product_brand"]),
        ],
    )
    model_pip = make_pipeline(preprocessing_ordinal_short, model)

    preds_agg_df, model_rec_paired_df, methods_sum_df, metrics_year_df = (
        pred_with_sklearn(
            model_pip,
            methods_sum_df,
            benchmark_rec_df,
            y_var="yield_gap",
            feat_to_train_df=features_agg_df.copy(),
            aggregate_train_set=False,
            method_group_choice=["rf", y_var, "ordinal"],
            show_plot=False,
            save_imp_feat=False,
            sub_dir=sub_dir,
        )
    )

    # Sklearn ---------------------------------------------------------------
    cat_attribs = ["product_brand"]

    num_features = [
        "rm",
        "lat",
        "lon",
        "iacornsr",
        "prcp_M4",
        "vp_mean_M2",
        "prcp_M3",
        "srad_sum_M3",
    ]
    preprocessing_dummies = ColumnTransformer(
        [
            ("num", num_pipeline_median, num_features),
            ("cat", cat_pipeline, cat_attribs),
        ],
    )
    params_dict = {
        "criterion": "absolute_error",
        "n_estimators": 10,
    }
    model = RandomForestRegressor(random_state=42)  # , n_jobs=-1, **params_dict)

    model_pip = make_pipeline(preprocessing_dummies, model)
    y_var = "yield_rel"

    if False:  # Explore
        plot_learning_curve(model_pip, features_df, y_var="yield_kg_ha")
        plot_pipeline_feature_importance(model_pip, cat_attribs)
        select_features_rf()

    preds_agg_df, model_rec_paired_df, methods_sum_df, metrics_year_df = (
        pred_with_sklearn(
            model_pip,
            methods_sum_df,
            benchmark_rec_df,
            y_var="yield_rel",
            feat_to_train_df=features_agg_df.copy(),
            aggregate_train_set=False,
            method_group_choice=["rf", y_var, "manual"],
            show_plot=False,
            save_imp_feat=False,
            sub_dir=sub_dir,
        )
    )

    # Model ----------------------------------------------------------------
    model = Ridge(
        alpha=0.1,
        solver="cholesky",
    )
    model = Ridge(alpha=0.1, solver="auto")
    model_pip = make_pipeline(preprocessing_dummies, model)

    preds_agg_df, model_rec_paired_df, methods_sum_df, metrics_year_df = (
        pred_with_sklearn(
            model_pip,
            methods_sum_df,
            benchmark_rec_df,
            y_var="yield_rel",
            feat_to_train_df=features_agg_df.copy(),
            aggregate_train_set=False,
            method_group_choice=["ridge", y_var, "dummies"],
            show_plot=False,
            save_imp_feat=False,
            sub_dir=sub_dir,
        )
    )


if __name__ == "__main__":
    # plot_scatterplots_monthly(sub_dir)
    # plot_scatterplots_soil(sub_dir)
    model_test_loop(crop, sub_dir, dir_path)
    # get_preds_metrics(dir_path, update=True, processes_use=3)
    # /root/.local/share/virtualenvs/local-kt70g0qw/bin/python /home/mandrini/repositories/seed_rec_article/dev_code/models/M2_models_rmse.py

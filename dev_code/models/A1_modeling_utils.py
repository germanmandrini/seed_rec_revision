import os
import shutil
import sys
import time
import glob
import pandas as pd
import numpy as np
import geopandas as gpd
import matplotlib.pyplot as plt
import seaborn as sns
from plotnine import *
from IPython.display import display
import catboost as cb
import re
import io
import itertools
import sklearn
from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import root_mean_squared_error, r2_score
from scipy.stats import pearsonr
import multiprocessing
from functools import partial
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler, OrdinalEncoder

import random

sklearn.set_config(display="diagram")

sys.path.append("/home/mandrini/repositories/")

from dagtools.dagtools.utils.plotting import *
from dagtools.dagtools.utils.gsheets import *
from ds_utils.utils import (
    plot_feature_CatBoostRanker,
    plot_feature_importances,
    check_and_make_directory,
    delete_parquet_files,
)
from dagtools.dagtools.boundaries.boundaries import *


sys.path.append("/home/mandrini/repositories/seed_rec_article/dev_code/")
sys.path.append("/home/ramir713/repos/seed_rec_article/dev_code/")
from seeds_utils import get_feat_cols, concatenate_elements


from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from scipy.spatial import distance_matrix



# https://www.kaggle.com/code/ryannolan1/kaggle-housing-youtube-video
# Python Tutorials: https://www.youtube.com/playlist?list=PLcQVY5V2UY4JlNQqDqmxwXgUy6QGhpgVY
# Scikit-Learn Tutorials: https://www.youtube.com/playlist?list=PLcQVY5V2UY4LNmObS0gqNVyNdVfXnHwu8

# Load spatial data
# states_gdf = get_us_states(coterminous=True).to_crs("epsg:5070")
# lakes_gdf = get_great_lakes(coterminous=True).to_crs("epsg:5070")
pd.set_option("display.max_columns", 500)

# states_gdf = (
#     get_us_states(coterminous=True)
#     .to_crs("epsg:5070")
#     .rename({"name_abbv": "state_abbv"}, axis=1)
# )
# lakes_gdf = get_great_lakes(coterminous=True).to_crs("epsg:5070")
# # rm_gdf = gpd.read_file(
# #     f"/depot/ciampitti/data/mandrini/seed_rec_article/data/{crop}/rm_zones4.gpkg"
# # ).to_crs("EPSG:5070")

# --------------------------------------------------------------
# Load Features
# --------------------------------------------------------------


def reescale_to_max(df, var):
    df = df.copy()
    pred_max_s = df.groupby(["id_trial"])[var].transform("max")
    df[var] = df[var] - pred_max_s
    return df[var]


def aggregate_reps(features_df, feat_dict):
    # The covs are the same for trial x year
    cols_grp1 = [
        "state_abbv",
        "id_loc",
        "id_trial",
        "irrigate",
        "year",
        "maturity",
        "scenario",
        "source_name",
        "gdm_region",
        "gdm_region_abbv",
    ]
    cols_avg = (
        feat_dict["spatial"]
        + feat_dict["mgmt"]
        + feat_dict["soil"]
        + feat_dict["weather_monthly"]
        + ["ei_kg_ha"]
    )
    cols_avg = list(
        set(cols_avg).difference(set(cols_grp1))
    )  # rm zone is part of the cols_grp1
    covs_agg = features_df.groupby(cols_grp1, dropna=False)[cols_avg].mean().reset_index()

    assert (
        features_df.groupby(cols_grp1)["ei_kg_ha"].nunique().nunique() == 1
    ), "There is an issue with ei_kg_ha"

    # -------------------------------------------------------------------
    # Check there is only one of these per id_trial
    trials_len = len(features_df[["scenario", "id_trial"]].drop_duplicates())
    agg_len = len(covs_agg)
    assert trials_len == agg_len, "There is an issue with the covs aggregation"

    if False:
        subset_cols = [
            "scenario","id_trial",
        ]
        covs_agg[covs_agg.duplicated(subset=subset_cols, keep=False)]

        features_df[features_df.duplicated(subset=subset_cols, keep=False)]

        filter_v = {
            "id_trial": "116559720211_1",
            # "state_abbv": "IN",
            "product_brand": "gdm_sut211580"
        }
        features_df.loc[(features_df[list(filter_v)] == pd.Series(filter_v)).all(axis=1)]
        covs_agg.loc[(covs_agg[list(filter_v)] == pd.Series(filter_v)).all(axis=1)]

        subset_cols = [
            "scenario","id_trial", "yield_kg_ha"
        ]
        features_df.drop_duplicates(subset=subset_cols, keep=False)
    # -------------------------------------------------------------------
    # The yields are by product x trial x year
    cols_grp2 = cols_grp1 + [
        "product_brand",
        "brand_name",
        "rm",
        "rm_group",
        "pack",
    ]

    yields_agg = (
        features_df.groupby(cols_grp2, dropna=False).agg(
            yield_kg_ha=("yield_kg_ha", "mean"),
            yield_rel=("yield_rel", "mean"),
            yield_gap=("yield_gap", "mean"),
            yield_loss=("yield_loss", "mean"),
            rep_cnt=("yield_kg_ha", "count"),
            # year_cnt=("year", "nunique"),
            # trial_cnt=("id_trial", "nunique"),
        )
    ).reset_index()

    # -------------------------------------------------------------------
    # Add name sample (one per product_brand)
    # name_sample = (
    #     features_df[["product_brand", "product", "pack", "year"]]
    #     .sort_values("year")
    #     .drop_duplicates()
    # )

    # name_sample_sum = (
    #     name_sample.groupby("product_brand")
    #     .agg(
    #         product=("product", "last"),
    #         pack=("pack", "last"),
    #         # product_nunique=("product", "nunique"),
    #     )
    #     .reset_index()
    # )
    # -------------------------------------------------------------------
    # Check there is only one of these per id_trial
    trials_x_hyb_len = len(features_df[["product_brand", "id_trial"]].drop_duplicates())
    agg_len = len(yields_agg)
    assert trials_x_hyb_len == agg_len, "There is an issue with the yield aggregation"
    # -------------------------------------------------------------------
    features_agg_df = pd.merge(yields_agg, covs_agg, how="left")
    # features_agg_df = pd.merge(features_agg_df, name_sample_sum, how="left")

    if False:
        # features_agg_df = add_relative_yield(features_agg_df)
        ggplot(features_agg_df) + geom_point(aes(x="yield_gap", y="yield_gap2"))

        features_agg_df.loc[
            [abs(features_agg_df["yield_gap"] - features_agg_df["yield_gap2"]).idxmax()]
        ]
        features_agg_df.loc[
            features_agg_df["yield_gap"] != features_agg_df["yield_gap2"]
        ]

        filter_v = {
            "id_trial": "OFGC20127173_0034",
            "state_abbv": "IN",
            # "product_brand": "pioneer_p1380"
        }
        features_df.loc[
            (features_df[list(filter_v)] == pd.Series(filter_v)).all(axis=1)
        ]
        features_agg_df.loc[
            (features_agg_df[list(filter_v)] == pd.Series(filter_v)).all(axis=1)
        ]
    return features_agg_df


def filter_seen_combinations(train_df, test_df, process_type="loyo"):
    """
    The test_df has a seen column that tells if a product has been seen before.
    Here we filter the seen products for that test year from the training data
    """
    if "seen" in test_df:
        # print("Returning previously obtained seen combinations")
        # Select the products that have been seen before (stablished by the loop by years)
        # and in those scn_selected. We don't neet the ones that are on other rms

        test_df = test_df.loc[
            (test_df["seen"] == 1) & (test_df["scn_selected"] == 1)
        ].copy()

        # Filter training data to only keep those seen products
        train_df = train_df.loc[
            train_df["product_brand"].isin(test_df["product_brand"].unique())
        ].copy()
    return train_df, test_df


# train_df = features_agg_df.copy()
def get_seen_combinations(train_df, crop, process_type="loyo"):
    """
    Only make predictions for those products that have been seen in the past
    ***Train has to have all data except the year to be predicted***
    """
    # Number of years in that same region ------------------------------------------
    # train_df.sort_values(["year"], ascending=[True, False], inplace=True)
    sum_df = (
        train_df.groupby(["scenario", "product_brand", "rm"], dropna=False)
        .agg(
            years_cnt=("year", "nunique"),
            reps_cnt_scenario=("id_trial", "nunique"),
            # source_name=("source_name", "last"),
        )
        .reset_index()
    )

    # # Number of times, anywhere, anytime ------------------------------------------
    sum_df["reps_cnt_all"] = sum_df.groupby(["product_brand", "rm"], dropna=False)[
        "reps_cnt_scenario"
    ].transform("sum")

    # Make seen only those that are not flagged by rm
    # sum_df = sum_df.loc[sum_df["rm_flag"] == 0].copy()

    # Take a look------------------------------------------
    sum_df.sort_values("reps_cnt_scenario", ascending=False).head(30)
    sum_df.loc[sum_df["years_cnt"] == 1].sort_values(
        "reps_cnt_all", ascending=False
    ).head(30)

    # Filter------------------------------------------
    if process_type == "loyo":
        if crop == "soybeans":
            # At least two years
            idx_1 = (
                (sum_df["years_cnt"] >= 2)
                & (sum_df["reps_cnt_scenario"] >= 10)
                & (sum_df["reps_cnt_all"] >= 30)
            )
            # Or fewer years but more reps
            # Check out: sum_df.loc[sum_df["years_cnt"] == 1].sort_values("reps_cnt_all", ascending=False).head(30)
            idx_2 = (
                (sum_df["years_cnt"] == 1)
                & (sum_df["reps_cnt_scenario"] >= 20)  # 30
                & (sum_df["reps_cnt_all"] >= 50)  # 100
            )
            seen_combinations = sum_df.loc[idx_1 | idx_2].drop_duplicates()

    seen_combinations = seen_combinations[
        ["scenario", "product_brand", "rm"]
    ].drop_duplicates()
    seen_combinations["seen"] = 1

    return seen_combinations


def add_seen_combinations(features_agg_df, crop, process_type, rm_sum=None):
    # if False:
    #     filter_v = {
    #         "brand_name": "pioneer",
    #         # "rm_zone": 2,
    #         # "state_abbv": "IA",
    #         # "year": 2023,
    #     }
    #     # Filter for exploration
    #     features_agg_df = features_agg_df.loc[
    #         (features_agg_df[list(filter_v)] == pd.Series(filter_v)).all(axis=1),
    #     ].reset_index(drop=True)
    initial_len = len(features_agg_df)

    """
    Add a column to the train_df to indicate if the combination has been seen in the past
    """
    out_ls = list()
    year = 2022
    for year in features_agg_df["year"].unique():
        idx_train = features_agg_df["year"] != year
        train_df = features_agg_df.loc[idx_train].copy()
        test_df = features_agg_df.loc[~idx_train].copy()
        seen_combinations = get_seen_combinations(train_df, crop, process_type)
        test_df.drop("seen", axis=1, errors="ignore", inplace=True)
        test_df = pd.merge(test_df, seen_combinations, how="left")
        test_df["seen"] = test_df["seen"].fillna(0)
        if False:
            # SUMMARY BY STATE
            seen_sum = (
                test_df.groupby(["scenario"])
                .agg(
                    seen=("seen", "sum"),
                    reps_cnt=("product_brand", "count"),
                    products_nunique_seen=(
                        "product_brand",
                        lambda x: x[test_df["seen"] == 1].nunique(),
                    ),
                    products_nunique_all=("product_brand", "nunique"),
                )
                .reset_index()
            )
            seen_sum["seen_frac"] = (seen_sum["seen"] / seen_sum["reps_cnt"]).round(
                2
            )
            seen_sum = seen_sum.sort_values(
                "reps_cnt", ascending=False
            ).reset_index(drop=True)
            display(seen_sum)
            # -----------------------------------------------
            # By Product
            sum1 = (
                test_df.groupby("product_brand")
                .agg(
                    seen=("seen", "sum"),
                    reps_cnt_test=("product_brand", "count"),
                )
                .sort_values("reps_cnt_test", ascending=False)
                .reset_index()
            )

            sum2 = (
                train_df.groupby("product_brand")
                .agg(
                    reps_cnt_train=("product_brand", "count"),
                    years_cnt=("year", "nunique"),
                )
                .reset_index()
            )
            sum_df = pd.merge(sum1, sum2, how="outer").sort_values(
                "reps_cnt_test", ascending=False
            )
            display(sum_df.loc[sum_df["seen"] > 0])

        out_ls.append(test_df)
    features_agg_df = pd.concat(out_ls, ignore_index=True)

    assert (
        len(features_agg_df) == initial_len
    ), "The output features has a different length"
    return features_agg_df


# df = features_agg_df.copy()
def add_scn_selected(df, crop, process_type):
    cols_grp_sum = ["scenario", "year"]

    scn_x_year_sum = (
        df.loc[df["seen"] == 1]
        .groupby(cols_grp_sum)
        .agg(
            products_nunique_seen=("product_brand", "nunique"),
            # products_nunique_seen=(
            #     "product_brand",
            #     lambda x: x[df["seen"] == 1].nunique(),
            # ),
            brands_nunique_seen=(
                "brand_name",
                lambda x: x[df["seen"] == 1].nunique(),
            ),
            trials_cnt=("id_trial", "nunique"),
        )
        .sort_values("products_nunique_seen", ascending=False)
        .reset_index()
    )

    # cols_grp_sum2 = cols_grp_sum+["id_trial"]
    # testing_trials_df = (df.loc[df["seen"] == 1].groupby(cols_grp_sum2).agg(
    #         products_nunique_seen=("product_brand", "nunique"),
    #       ).sort_values("products_nunique_seen", ascending=False)
    #     .reset_index())
    
    # testing_trials_sum = testing_trials_df.loc[testing_trials_df["products_nunique_seen"]>=20].groupby(cols_grp_sum1).size().reset_index(name="testing_trials_cnt")
    # scn_x_year_sum = pd.merge(scn_x_year_sum, testing_trials_sum, on=cols_grp_sum1, how="left")


    prod_lim, years_lim, testing_trials = (10, 4, 5)

    scn_x_year_sum = scn_x_year_sum.loc[
        (scn_x_year_sum["products_nunique_seen"] >= prod_lim) 
        # (scn_x_year_sum["testing_trials_cnt"] >= testing_trials)
    ]

    scn_sum = (
        scn_x_year_sum.groupby(["scenario"])
        .agg(
            trials_cnt=("trials_cnt", "sum"),
            years_cnt=("year", "nunique"),
        )
        .sort_values("trials_cnt", ascending=False)
        .reset_index()
    )

    idx_keep = (scn_sum["years_cnt"] >= years_lim) & (
        scn_sum["trials_cnt"] >= (scn_sum["years_cnt"] * 3)
    )

    # This are the regions we will keep
    scn_sum = scn_sum.loc[idx_keep]

    # Now let's select the scenarios x years
    keep_df = pd.merge(
        scn_x_year_sum,
        scn_sum[["scenario"]],
        how="inner",
    )

    # Identify the chosen scn x year in the datasets
    # NOTE: we don't drop them, as they are useful for the FINAL MODEL that will
    # have all the years, making more zones available
    keep_df = keep_df[cols_grp_sum].copy()
    keep_df["scn_selected"] = 1
    df.drop("scn_selected", axis=1, inplace=True, errors="ignore")
    df = pd.merge(df, keep_df, how="left")
    df["scn_selected"] = df["scn_selected"].fillna(0)
    return df


def add_scenarios_balanced(crop, sub_dir, features_df):
    features_df["gdm_region_abbv"] = features_df["gdm_region"].str.split(" ").str[-1]
    # Extract the GDM region abbreviation
    maturity_df = features_df[["gdm_region_abbv", "product_brand", "rm", "rm_group"]].drop_duplicates()
    
    # Calculate the median RM per region to split the observations ~50/50.
    # We use transform to align the calculated median back to the original rows, 
    # and round(1) to ensure the break is an exact value with one decimal.
    maturity_df["rm_break"] = (
        maturity_df.groupby("gdm_region_abbv")["rm"]
        .transform("median")
        .round(1)
    )
    # Assign groups: 'early' if RM is less than the break, else 'late' 
    maturity_df["maturity"] = np.where(
        maturity_df["rm"] < maturity_df["rm_break"], 
        "early", 
        "late"
    )

    # Add rm_group stats
    maturity_df["rm_min"] = maturity_df.groupby(["rm_group"])["rm"].transform("min").round(1)    
    maturity_df["rm_mean"] = maturity_df.groupby(["rm_group"])["rm"].transform("mean").round(1)
    maturity_df["rm_max"] = maturity_df.groupby(["rm_group"])["rm"].transform("max").round(1)
    

    # # For missing RM, assign them using the mean of the rm_group
    # maturity_df.loc[maturity_df["rm"].isna(), "maturity"] = np.nan
    # maturity_df.loc[(maturity_df["maturity"].isna()) & (maturity_df["rm_mean"] <= maturity_df["rm_break"]), "maturity"] = "early"    


    maturity_sum_df = maturity_df.groupby(["gdm_region_abbv", "rm_group", "maturity", "rm_break","rm_min", "rm_mean","rm_max"]).agg(
        count=("product_brand", "count"),
    ).reset_index()
    
    # Some RM groups are assigned to more than one maturity. Assign each rm group to only one maturity on a given region
    maturity_sum_df.sort_values(["gdm_region_abbv", "rm_group", "count"], ascending=False, inplace=True)
    maturity_sum_df.drop_duplicates(subset=["gdm_region_abbv",  "rm_group"], keep="first", inplace=True)

    # Merge the assigned maturity to features
    features_df2 = pd.merge(features_df, maturity_sum_df[["gdm_region_abbv", "rm_group", "maturity"]], on=["gdm_region_abbv", "rm_group"], how="left")

    if False:
        (features_df2.groupby(["gdm_region_abbv", "maturity"])
            .agg(
                rm_min=("rm", "min"),
                rm_max=("rm", "max"),
                trials_tot_cnt = ("id_trial", "nunique"),
                years_nunique=("year", "nunique"),            
            )
            .reset_index()
        )
        filter_v = {
                "gdm_region_abbv": "WEST",
                # "state_abbv": "IN",
                # "maturity": "late"
            }
        features_df2.loc[(features_df2[list(filter_v)] == pd.Series(filter_v)).all(axis=1)]

        maturity_sum_df.loc[(maturity_sum_df[list(filter_v)] == pd.Series(filter_v)).all(axis=1)].sort_values("rm_mean")

    # Now each trial splits into two maturities
    features_df2["id_trial"] = np.where(~features_df2["maturity"].isna(),
                                        features_df2["id_trial"].astype(str) + "_" + features_df2["maturity"], 
                                        features_df2["id_trial"])

    # Aggregate to verify counts, minimums, and maximums
    scenarios_df = (
        features_df2.groupby(["gdm_region_abbv", "maturity"], dropna=False)
        .agg(
            rm_min=("rm", "min"), 
            rm_max=("rm", "max"), 
            # break_point=("rm_break", "first"),
            count=("product_brand", "size")
        )
        .sort_values(["gdm_region_abbv", "rm_min"], ascending=[True, True])
        .reset_index()
    )

    # Filter out scenarios with 300 or fewer observations
    scenarios_df = scenarios_df.loc[scenarios_df["count"] > 300].copy()
    
    # Create the final scenario string label
    scenarios_df["scenario"] = scenarios_df["gdm_region_abbv"] + "_" + scenarios_df["maturity"]

    # Merge the valid scenarios back into the main DataFrame.
    # Keeping how="left" to match your original logic (rows with count < 300 will have NaN scenario)
    features_df2 = pd.merge(
        features_df2, 
        scenarios_df[["gdm_region_abbv", "maturity", "scenario"]], 
        on=["gdm_region_abbv", "maturity"], 
        how="left"
    )
    
    return features_df2 


process_type, products_hide, states_hide, only_seen = (
    "loyo",
    None,
    None,
    True,
)


def load_features(
    crop,
    sub_dir,
    process_type,
    gsheet_obj,
    sheet_id,
    only_seen=True,
    update=False,
):
    f_out_path = f"/depot/ciampitti/data/mandrini/seed_rec_article/data/{crop}/{sub_dir}/processed/features_agg_df.parquet"

    if (os.path.isfile(f_out_path)) and (not update):
        features_agg_df = pd.read_parquet(f_out_path)

    else:
        features_df = pd.read_parquet(
            f"/depot/ciampitti/data/mandrini/seed_rec_article/data/{crop}/{sub_dir}/processed/features.parquet",
        )
        
        # --------------------------------------------------------------
        # Some varieties were repeated because of how GDM does the scenarios, with overlapping RMs
        subset_cols = [
            "id_loc","id_trial", "product_brand","yield_kg_ha"
        ]
        features_df = features_df.drop_duplicates(subset=subset_cols, keep="first").reset_index(drop=True)
        # --------------------------------------------------------------
        # Fill missing RM
        features_df["rm"] = features_df["rm"].fillna(
            features_df.groupby("rm_group")["rm"].transform("mean")
        )
        # --------------------------------------------------------------
        # Drop Trials with few products (we don't trust the yield_gap)
        # (we could keep it if we wanted to predict yield)

        assert features_df["flag_low_cnt"].isna().sum() == 0, "There are nan flags"
        features_df = features_df.loc[features_df["flag_low_cnt"] == 0].reset_index(
            drop=True
        )

        # --------------------------------------------------------------
        if crop == "corn":
            features_df["rm"] = features_df["rm"].round(0)
        else:
            features_df["rm"] = features_df["rm"].round(1)
        
        # ----------------------------------------------------------------------------------------------
        # Check missing RM
        # Group by 'source_name' and calculate the proportion of NaN values in the 'rm' column
        nan_proportion = features_df.groupby("source_name")["rm"].apply(
            lambda x: x.isna().mean()
        )

        # Check if any source has more than 20% NaN values in the 'rm' column
        if (nan_proportion > 0.2).any():
            raise ValueError(
                f"Error: Some sources have more than 10% missing 'rm' values. Proportions: {nan_proportion[nan_proportion > 0.2]}"
            )
        # else:
        #     features_df.dropna(subset="rm", inplace=True)

        # Check that product_brand is unique and safe to use as replacement of product_clean x brand_name
        test1 = features_df[
            ["brand_name", "product_clean", "product_brand", "rm"]
        ].drop_duplicates()
        test2 = features_df[["brand_name", "product_clean"]].drop_duplicates()

        assert len(test1) == len(
            test2
        ), "There is an issue with the product_brand columns, or RM"

        if False:
            subset_cols = [
                "brand_name",
                "product_clean",
            ]
            test1[test1.duplicated(subset=subset_cols, keep=False)]
            filter_v = {
                "product_brand": "pioneer_p0487",
                # "state_abbv": "IN",
                # "product_brand": "pioneer_p1380"
            }
            df = features_df.loc[
                (features_df[list(filter_v)] == pd.Series(filter_v)).all(axis=1)
            ]
        # Filter by Irrigate Argument--------------------------------------------------------------------
        # Just in case make sure irrigate is str
        if False:
            features_df["irrigate"] = (
                features_df["irrigate"].astype(float).astype(int).astype(str)
            )
            features_df = features_df.loc[
                features_df["irrigate"] == str(irrigate)
            ].copy()

        assert features_df["lat"].isna().sum() == 0, "There are nan coordinates"
        # assert (
        #     features_df["location_name"].isna().sum() == 0
        # ), "There are nan location_name"

        # Drop columns with many NaN values --------------------------------------
        tol_nan = len(features_df) * 0.2
        cols_to_drop = features_df.columns[features_df.isna().sum() > tol_nan].tolist()
        if "pack" in cols_to_drop:
            cols_to_drop.remove("pack")
        if len(cols_to_drop) > 0:
            print("Missing values per column")
            display(
                features_df.isna().sum(axis=0).sort_values(ascending=False).head(10)
            )
            print("Columns to drop:", cols_to_drop)
            # Drop these columns from the DataFrame
            features_df = features_df.drop(columns=cols_to_drop)

        # Add Total Period Features ----------------------------------------------
        features_df["prcp_M1_4"] = features_df.filter(regex=r"prcp_M\d{1}$").sum(axis=1)
        features_df["srad_sum_M1_4"] = features_df.filter(
            regex=r"srad_sum_M\d{1}$"
        ).sum(axis=1)

        # Add scenarios ----------------------------------------------
        features_df = add_scenarios_balanced(crop, sub_dir,features_df)
        
        # Check that id_loc x year is equal to id_trial ----------------------------------
        check_b = len(
            features_df[["id_loc", "id_trial", "year"]].drop_duplicates()
        ) == len(features_df["id_trial"].unique())
        assert check_b, "There is issue with id columns"
        if False:
            df = features_df[["id_loc", "id_trial", "maturity","year"]].drop_duplicates()
            df[df.duplicated(subset=["id_trial"], keep=False)]

        
        # Get features dict ------------------------------------------------------------------------
        num_attribs_all, feat_dict = get_feat_cols(features_df)
        # ----------------------------------------------------------------------------------------------
        # Aggregate Yield for same product
        features_agg_df = aggregate_reps(features_df, feat_dict)

        # ----------------------------------------------------------------------------------------------
        # Add Seen Combinations
        features_agg_df = add_seen_combinations(features_agg_df, crop, process_type)
        features_agg_df.groupby("year")["seen"].sum()

        if False:
            # SUMMARY        
            seen_sum = (
                features_agg_df
                .groupby(["scenario", "year"])
                .agg(
                    seen=("seen", "sum"),
                    reps_cnt=("product_brand", "count"),
                    products_nunique_seen=(
                        "product_brand",
                        lambda x: x[features_agg_df["seen"] == 1].nunique(),
                    ),
                    products_nunique=("product_brand", "nunique"),
                )
                .reset_index()
            )
            seen_sum["seen_frac"] = (seen_sum["seen"] / seen_sum["reps_cnt"]).round(2)
            seen_sum = seen_sum.sort_values(
                "products_nunique", ascending=False
            ).reset_index(drop=True)
            display(seen_sum)
            filter_v = {
                "scenario": "EC_late",
                # "state_abbv": "IN",
                # "product_brand": "gdm_sut211580"
            }
            seen_sum.loc[(seen_sum[list(filter_v)] == pd.Series(filter_v)).all(axis=1)]

        # ----------------------------------------------------------------------------------------------
        # Select Scenarios that have a good amount of products and years
        # These are used for making prediction (testing). For training we use everything
        features_agg_df = add_scn_selected(features_agg_df, crop, process_type)

        features_agg_df["scn_selected"] = 1

        features_agg_df.loc[features_agg_df["scn_selected"] == 1].groupby("year")[
            "seen"
        ].sum()

        # ----------------------------------------------------------------------------------------------
        # Print summary of the seen combinations and selected scenarios
        trials_cnt_initial = features_df.loc[:,"id_trial"].nunique()    
        trials_cnt_seen = features_agg_df.loc[(features_agg_df["seen"]==1)&(features_agg_df["scn_selected"]==1),"id_trial"].nunique()
        trials_cnt_selected = features_agg_df.loc[(features_agg_df["seen"]==1)&(features_agg_df["scn_selected"]==1),"id_trial"].nunique()
        
        trials_cnt_products = features_agg_df.loc[(features_agg_df["seen"]==1)&(features_agg_df["scn_selected"]==1)].groupby("id_trial")["product_brand"].nunique().reset_index(name="products_nunique")
        trials_with_many_products = trials_cnt_products.loc[trials_cnt_products["products_nunique"]>=20].shape[0]

        print(f"Total trials: {trials_cnt_initial}, Trials with seen combinations: {trials_cnt_seen},\nTrials in selected scenarios: {trials_cnt_selected},Trials with 20 or more products: {trials_with_many_products}")
        # --------------------------------------------------------------------
        # Identify duplicate rows based on subset of columns
        subset_cols = ["product_brand", "id_loc", "id_trial", "year"]
        test_dup = features_agg_df[
            features_agg_df.duplicated(subset=subset_cols, keep=False)
        ]
        assert len(test_dup) == 0, "Something wrong with the aggregation"
        features_agg_df.to_parquet(f_out_path)

    # --------------------------------------------------------------------
    # Re-obtain the features dictionary with the aggregated features
    num_attribs_all, feat_dict = get_feat_cols(features_agg_df)
   
    
    # Filter products that were ever seen ------------------------------------
    if only_seen:
        """
        - seen means the material was seen in a given scenario before, with a reasonable number of reps and years
        it also drops products with scenario that are not common in that scenario zone
        - scn_selected identifies scenario that have a reasonable number of materials to make predictions
        - for training, we want to use all the observations of a material that was ever seen somewhere,
        even if the observation is on an scenario for which we will not make predictions. On the contrary, we don't
        want to overwhelm the model with materials that were not seen
        - here we filter those materials that were ever seen somewhere
        """
        # Filter materials that were ever seen on scn selected
        products_seen = features_agg_df.loc[
            (features_agg_df["scn_selected"] == 1) & (features_agg_df["seen"] == 1),
            "product_brand",
        ].unique()
        features_agg_df = features_agg_df.loc[
            features_agg_df["product_brand"].isin(products_seen)
        ].reset_index(drop=True)

    # ----------------------------------------------------------------------------------------------
    # Add a check that we are not loosing a source_name
    test_df = (
        features_agg_df.loc[
            (features_agg_df["seen"] == 1) & (features_agg_df["scn_selected"] == 1)
        ]
        .groupby("source_name")
        .agg(
            years_nunique=("year", "nunique"),
            brands_nunique=("brand_name", "nunique"),
            product_nunique=("product_brand", "nunique"),
        )
        .reset_index()
    )
    if process_type == "loyo":
        test_bool = (
            all(test_df["years_nunique"] >= 5)
            & all(test_df["brands_nunique"] >= 7)
            & all(test_df["product_nunique"] >= 7)
        )
 

    assert test_bool, "Some source_name has very few data"

    if test_df["source_name"].nunique() < 2:
        print(f"Warning: Only one source_name available for {crop}")

    assert features_agg_df["rm"].isna().sum() == 0, "All missing RM values are being dropped"

    return num_attribs_all, feat_dict, features_agg_df


# --------------------------------------------------------------
# Multiple Regression Plots
# --------------------------------------------------------------
def plot_scatterplots_monthly(
    crop, irrigate, sub_dir, feat_dict, features_agg_df, by_rm_zone=True
):
    # feat_dict["spatial"] + feat_dict["mgmt"] + feat_dict["soil"] +
    weather_monthly_tmp = [i for i in feat_dict["weather_monthly"] if "1_4" not in i]
    weather_monthly_tmp = [i for i in weather_monthly_tmp if "srad_sum" not in i]
    cols_grp = feat_dict["id"] + weather_monthly_tmp

    if by_rm_zone:
        # Group by rm zone to reduce number of points in the graph
        ei_df = (
            features_agg_df.groupby(["scenario", "year"])[
                weather_monthly_tmp + ["yield_kg_ha"]
            ]
            .mean()
            .reset_index()
        )
    else:
        ei_df = (
            features_agg_df
            # .loc[
            #     (features_df["brand_name"] == "four star")
            #     & (features_df["product_brand"] == "6d47")
            # ]
            .groupby(cols_grp)["yield_kg_ha"]
            .mean()
            .reset_index()
        )

    df_long = ei_df.melt(
        id_vars=["yield_kg_ha", "scenario", "year"],
        var_name="feature_period",
        value_name="value",
    )

    # Extract month and feature type
    # df_long['month'] = df_long['feature'].str.extract(r'_M(\d)$')
    df_long["period"] = df_long["feature_period"].str.extract(r"_M(.+)")

    df_long["feature"] = df_long["feature_period"].str.extract(r"(^[a-z_]+)_M\d")
    df_long = df_long.loc[df_long["period"] != "1_4"]

    df_long["feature"].value_counts()

    # Drop the original vpdmin and vpdmax
    df_long = df_long.loc[~df_long["feature"].isin(["tmin", "tmax"])]

    # Calculate vpdmean
    cols_mean = ["vpdmin", "vpdmax"]
    vpdmean_df = (
        df_long.loc[df_long["feature"].isin(cols_mean)]
        .groupby(["scenario", "year", "period"])
        .agg(yield_kg_ha=("yield_kg_ha", "mean"), value=("value", "mean"))
        .reset_index()
    )
    vpdmean_df["feature"] = "vpdmean"

    # Drop the original vpdmin and vpdmax
    df_long = df_long.loc[~df_long["feature"].isin(cols_mean)]
    df_long = pd.concat([df_long, vpdmean_df], ignore_index=True)

    # Convert period to int
    df_long["period"] = df_long["period"].astype(int)

    # Define custom labels
    feature_labels = {
        "prcp": "Precipitation (mm)",
        "srad_mean": "Daily Mean Radiation (MJ/m2)",
        # 'srad_sum': 'Total Radiation (MJ*1e8/m2)',
        "tmean": "Mean Temperature (C)",
        "vp_mean": "Mean Vapor Pressure (Pa)",
        # PRISTM
        "vpdmax": "Max Vapor Pressure (Pa)",
        "vpdmin": "Min Vapor Pressure (Pa)",
        "vpdmean": "Mean Vapor Pressure (Pa)",
        "tmax": "Max Temperature (C)",
        "tmin": "Min Temperature (C)",
    }

    # Map feature_type to custom labels
    df_long["feature_label"] = df_long["feature"].map(feature_labels)

    # Plot
    g = sns.FacetGrid(
        df_long,
        row="period",
        col="feature_label",
        sharex=False,
        sharey=False,
        margin_titles=True,
    )
    g.map(
        sns.regplot,
        "value",
        "yield_kg_ha",
        color=DAG_YELLOW,
        lowess=True,
        line_kws=dict(color=DAG_GREEN),
    )

    # Set axis labels and titles
    g.set_axis_labels("", "Yield (kg/ha)")

    g.set_titles(row_template="Month: {row_name}", col_template="{col_name}")

    # Adjust plot
    # g.add_legend()
    plt.subplots_adjust(top=0.9)
    g.figure.suptitle("Yield vs Monthly Weather Features", y=0.94)

    # Remove column titles and set custom x-axis labels
    # for ax, feature_type in zip(g.axes.flat, g.col_names):
    #     ax.set_xlabel(feature_labels.get(feature_type, ''))

    # Save the plot
    plt.savefig(
        f"/depot/ciampitti/data/mandrini/seed_rec_article/figures/{crop}/{sub_dir}/scatterplot_month_{irrigate}.png",
        dpi=300,
    )
    plt.show()


def plot_scatterplots_soil(
    crop, irrigate, sub_dir, feat_dict, features_agg_df, by_rm_zone=True
):
    # feat_dict["spatial"] + feat_dict["mgmt"] + feat_dict["soil"] +

    [i for i in features_agg_df if "nccpi" in i]
    if sub_dir == "icpt":
        cols_plot = ["iacornsr", "nccpi3corn", "prcp_M1_4"]
    else:
        cols_plot = ["nccpi3corn", "prcp_M1_4", "nccpi3soy"]

    if by_rm_zone:
        # Group by rm zone to reduce number of points in the graph
        cols_avg = ["lon", "lat"] + feat_dict["mgmt"] + cols_plot
        ei_df = (
            features_agg_df.groupby(["scenario", "year"])[
                cols_avg + ["yield_kg_ha"]
            ]
            .mean()
            .reset_index()
        )
    else:
        cols_grp = (
            feat_dict["id"] + feat_dict["spatial"] + feat_dict["mgmt"] + cols_plot
        )
        ei_df = features_agg_df.groupby(cols_grp)["yield_kg_ha"].mean().reset_index()

    df_long = ei_df.drop(
        feat_dict["id"] + ["scenario"], axis=1, errors="ignore"
    ).melt(id_vars=["yield_kg_ha"], var_name="feature", value_name="value")

    # Define custom labels
    df_long["feature"].unique()
    feature_labels = {
        "lon": "Longitude",
        "lat": "Latitude",
        "prcp_M1_4": "Precipitation (mm)",
        "srad_mean": "Mean Radiation (MJ*1e8/m2)",
        "plant_doy": "Planting (DOY)",
        "iacornsr": "IACornsr",
        "nccpi3corn": "NCCPI (Corn)",
        "nccpi3soy": "NCCPI (Soy)",
    }

    # Map feature_type to custom labels
    df_long["feature_label"] = df_long["feature"].map(feature_labels)
    df_long.sort_values("feature_label", inplace=True)

    # Plot
    g = sns.FacetGrid(
        df_long,
        col="feature_label",
        col_wrap=3,
        sharex=False,
        sharey=False,
        margin_titles=True,
    )
    g.map(
        sns.regplot,
        "value",
        "yield_kg_ha",
        color=DAG_YELLOW,
        lowess=True,
        line_kws=dict(color=DAG_GREEN),
    )

    # Remove "feature_label=" from facet titles
    for ax in g.axes.flat:
        ax.set_title(ax.get_title().split("=")[-1])
    # Set axis labels and titles
    g.set_axis_labels("", "Yield (kg/ha)")

    # Adjust plot
    g.figure.suptitle("Yield vs Features", y=1.05)

    # Save the plot
    plt.savefig(
        f"/depot/ciampitti/data/mandrini/seed_rec_article/figures/{crop}/{sub_dir}/scatterplot_features_{irrigate}.png",
        dpi=300,
    )
    plt.show()


# # --------------------------------------------------------------
# # Benchmark
# # --------------------------------------------------------------

# preds_agg_df = features_agg_df.copy()
def filter_preds(preds_agg_df, product_cnt=20, process_type="loyo"):
    """
    Filter those trials that have a minimum number of predicted products. If a product has not
    been seen in the train set, it will not have a prediction. If the trial has less than
    a minimum number of products, it will be filtered out.
    """
    if False:
        # Explore trial count with different limits
        product_cnt =20
        sum_df = (
            features_agg_df.loc[features_agg_df["seen"] == 1]
            .groupby(["id_trial", "year", "gdm_region_abbv"])
            .agg(products_nunique=("product_brand", "nunique"))
            .sort_values("products_nunique", ascending=True)
            .reset_index()
        )
        sum_df = sum_df.loc[sum_df["products_nunique"] >= product_cnt]
        sum_df = (
            sum_df.groupby(["year", "gdm_region_abbv"])
            .size()
            .reset_index(name="trials_cnt")
        )
        display(sum_df)
    sum_df = (
        preds_agg_df.loc[(preds_agg_df["seen"] == 1)]
        .groupby(["id_trial", "scenario", "year"])
        .agg(products_nunique=("product_brand", "nunique"))
        .sort_values("products_nunique", ascending=False)
        .reset_index()
    )

    
    # Filter trials with more than certain number of products
    sum_df = (
        sum_df.loc[sum_df["products_nunique"] >= product_cnt]
        # .drop("products_nunique", axis=1)
        .copy()
    )

    preds_agg_filt_df = pd.merge(preds_agg_df, sum_df, how="inner")

    # Filter scenarios with enough data 
    prod_lim, years_lim, testing_trials = (10, 2, 5)

    scn_sum = sum_df.groupby(["scenario"]).agg(year_nunique=("year", "nunique"), testing_trials=("id_trial", "nunique")).reset_index()
    scn_sum = scn_sum.loc[(scn_sum["testing_trials"]>=testing_trials) & (scn_sum["year_nunique"]>=years_lim)]
    
    preds_agg_filt_df["scn_selected"] = np.where(preds_agg_filt_df["scenario"].isin(scn_sum["scenario"]), 1, 0)

    preds_agg_filt_df = preds_agg_filt_df.loc[
        (preds_agg_filt_df["seen"] == 1) & (preds_agg_filt_df["scn_selected"] == 1)
    ].copy()
    return preds_agg_filt_df


# y_var = "yield_kg_ha"
def get_benchmark_recommendation_scn_loyo(features_agg_df, y_var):
    """
    The benchmark gets the ranking of products for a scenario x year, following a leave-one-year-out (LOYO) approach.
    Then for each trial on an unseen year will use the ranking build with the other years, and recommend the highest
    yielding product among the availables on that trial.

    """
    # Get the ranking by scn for unseen years
    ranking_ls = list()
    year = 2021
    for year in features_agg_df["year"].unique():
        idx_train = features_agg_df["year"] != year
        train_df = features_agg_df.loc[idx_train].copy()
        test_df = features_agg_df.loc[~idx_train].copy()

        # For each year, filter all the other years and get the ranking
        ranking_tmp = (
            train_df.groupby(["scenario", "product_brand", "rm"])
            .agg(
                yield_pred=(y_var, "mean"),
                scn_rep_cnt=("rep_cnt", "sum"),
            )
            .reset_index()
        )
        
        ranking_tmp = ranking_tmp.sort_values(
            ["scenario", "yield_pred"], ascending=[True, False]
        )
        ranking_tmp["year"] = year

        if False:
            filter_v = {
                # "id_trial": "1kdvu7f4dm7ls7qjyrqpedx7j5p",
                # "seen": 1,
                "product_brand": "dekalb_dkc6434",
                "state_abbv": "IA",
                "rm_zone": 111,
            }
            train_df.loc[(train_df[list(filter_v)] == pd.Series(filter_v)).all(axis=1)]
            test_df.loc[(test_df[list(filter_v)] == pd.Series(filter_v)).all(axis=1)]

        ranking_ls.append(ranking_tmp)

    ranking_scn_df = pd.concat(ranking_ls, ignore_index=True)

    # Merge the predicted yield
    preds_agg_df = pd.merge(features_agg_df, ranking_scn_df, on=["scenario", "product_brand", "rm", "year"], how="left")
    preds_agg_df["yield_obs"] = preds_agg_df["yield_kg_ha"].copy()

    if False:
        filter_v = {
            # "id_trial": "1kdvu7f4dm7ls7qjyrqpedx7j5p",
            # "seen": 1,
            # "product_brand": "channel_20067",
            "state_abbv": "ND",
            "rm_zone": 75,
        }
        train_df.loc[(train_df[list(filter_v)] == pd.Series(filter_v)).all(axis=1)]
        test_df.loc[(test_df[list(filter_v)] == pd.Series(filter_v)).all(axis=1)]

        preds_agg_df.loc[
            (preds_agg_df[list(filter_v)] == pd.Series(filter_v)).all(axis=1)
        ]
        features_agg_df.loc[
            (features_agg_df[list(filter_v)] == pd.Series(filter_v)).all(axis=1)
        ]
        ranking_scn_df.loc[
            (ranking_scn_df[list(filter_v)] == pd.Series(filter_v)).all(axis=1)
        ]
    # Here we filter the seen products and the right scenarios
    preds_agg_df = filter_preds(preds_agg_df)

    preds_agg_df.sort_values("yield_pred", ascending=False, inplace=True)
    # Select top prediction
    model_rec_df = (
        preds_agg_df.groupby(["id_loc", "id_trial","year"])
        .head(1)
        .reset_index(drop=True)
    )

    print(
        f"Recommended {model_rec_df['product_brand'].nunique()} unique products on {len(model_rec_df)} trials"
    )
    cols_keep = ["id_loc", "id_trial", "year", "product_brand", "yield_kg_ha"]
    model_rec_df = model_rec_df[cols_keep].copy()
    model_rec_df.rename({"yield_kg_ha": "yield_model"}, axis=1, inplace=True)

    return ranking_scn_df, preds_agg_df, model_rec_df

# y_var = "yield_kg_ha"
def get_benchmark_recommendation_country_loyo(features_agg_df, y_var):
    """
    The benchmark gets the ranking of products for a scenario x year, following a leave-one-year-out (LOYO) approach.
    Then for each trial on an unseen year will use the ranking build with the other years, and recommend the highest
    yielding product among the availables on that trial.

    """
    # Get the ranking by scn for unseen years
    ranking_ls = list()
    year = 2021
    for year in features_agg_df["year"].unique():
        idx_train = features_agg_df["year"] != year
        train_df = features_agg_df.loc[idx_train].copy()
        test_df = features_agg_df.loc[~idx_train].copy()

        # For each year, filter all the other years and get the ranking
        ranking_tmp = (
            train_df.groupby(["product_brand", "rm"])
            .agg(
                yield_pred=(y_var, "mean"),
                rep_cnt=("rep_cnt", "sum"),
            )
            .reset_index()
        )
        ranking_tmp = ranking_tmp.sort_values(
            ["yield_pred"], ascending=[False]
        )
        ranking_tmp["year"] = year

        if False:
            filter_v = {
                # "id_trial": "1kdvu7f4dm7ls7qjyrqpedx7j5p",
                # "seen": 1,
                "product_brand": "dekalb_dkc6434",
                "state_abbv": "IA",
                "rm_zone": 111,
            }
            train_df.loc[(train_df[list(filter_v)] == pd.Series(filter_v)).all(axis=1)]
            test_df.loc[(test_df[list(filter_v)] == pd.Series(filter_v)).all(axis=1)]

        ranking_ls.append(ranking_tmp)

    ranking_df = pd.concat(ranking_ls, ignore_index=True)

    # Merge the predicted yield
    preds_agg_df = pd.merge(features_agg_df, ranking_df, on=["product_brand", "rm", "year"], how="left")
    preds_agg_df["yield_obs"] = preds_agg_df["yield_kg_ha"].copy()

    if False:
        filter_v = {
            # "id_trial": "1kdvu7f4dm7ls7qjyrqpedx7j5p",
            # "seen": 1,
            # "product_brand": "channel_20067",
            "state_abbv": "ND",
            "rm_zone": 75,
        }
        train_df.loc[(train_df[list(filter_v)] == pd.Series(filter_v)).all(axis=1)]
        test_df.loc[(test_df[list(filter_v)] == pd.Series(filter_v)).all(axis=1)]

        preds_agg_df.loc[
            (preds_agg_df[list(filter_v)] == pd.Series(filter_v)).all(axis=1)
        ]
        features_agg_df.loc[
            (features_agg_df[list(filter_v)] == pd.Series(filter_v)).all(axis=1)
        ]
        ranking_df.loc[
            (ranking_df[list(filter_v)] == pd.Series(filter_v)).all(axis=1)
        ]
    # Here we filter the seen products and the right scenarios
    preds_agg_df = filter_preds(preds_agg_df)

    preds_agg_df.sort_values("yield_pred", ascending=False, inplace=True)
    # Select top prediction
    model_rec_df = (
        preds_agg_df.groupby(["id_loc", "id_trial","year"])
        .head(1)
        .reset_index(drop=True)
    )

    print(
        f"Recommended {model_rec_df['product_brand'].nunique()} unique products on {len(model_rec_df)} trials"
    )
    cols_keep = ["id_loc", "id_trial", "year", "product_brand", "yield_kg_ha"]
    model_rec_df = model_rec_df[cols_keep].copy()
    model_rec_df.rename({"yield_kg_ha": "yield_model"}, axis=1, inplace=True)

    return ranking_df, preds_agg_df, model_rec_df

def get_expost_recommendations(preds_agg_df):
    """
    Recommend the best product for each trial on a given year
    """

    ranking_tmp = preds_agg_df.sort_values(
        ["id_trial", "yield_kg_ha"], ascending=False
    ).copy()

    ranking_tmp["rank"] = ranking_tmp.groupby(
        [
            "id_trial",
            "year",
        ]
    )[
        "yield_kg_ha"
    ].rank(ascending=False, method="first")

    cols_keep = ["id_loc", "id_trial", "year", "product_brand", "yield_kg_ha", "rank"]
    ranking_tmp = ranking_tmp[cols_keep].copy()

    top1_df = ranking_tmp.groupby("id_trial").head(1).copy()
    top1_df["choice"] = "top1"
    top5_df = (
        ranking_tmp.groupby("id_trial").head(5).groupby("id_trial").sample(1).copy()
    )
    top5_df["choice"] = "top5"
    # top10_df = (
    #     ranking_tmp.groupby("id_trial").head(10).groupby("id_trial").sample(1).copy()
    # )
    # top10_df["choice"] = "top10"

    # Closest to the trial median --------------------------------
    yield_trial_median = ranking_tmp.groupby(
        [
            "id_trial",
            "year",
        ]
    )[
        "yield_kg_ha"
    ].transform("median")
    ranking_tmp["yield_med_diff_abs"] = abs(
        ranking_tmp["yield_kg_ha"] - yield_trial_median
    )
    ranking_tmp.sort_values(
        ["id_trial", "yield_med_diff_abs"], ascending=True, inplace=True
    )
    mid_table_df = ranking_tmp.groupby("id_trial").head(1).copy()
    mid_table_df["choice"] = "mid_table"
    mid_table_df.sort_values("rank")
    # --------------------------------

    benchmark_trial_df = pd.concat([top1_df, top5_df, mid_table_df], ignore_index=True)
    benchmark_trial_df["group"] = "trial"
    benchmark_trial_df["method"] = "ex-post"
    return benchmark_trial_df


# by_year = False
def get_metrics_run(benchmark_rec_df, model_rec_df, preds_agg_df, by_year=False):
    cols_sel = list(
        set(
            ["id_loc", "id_trial", "year", "yield_model", "product_brand", "train_size"]
        ).intersection(model_rec_df.columns)
    )
    assert len(benchmark_rec_df) == len(
        model_rec_df
    ), "Model doesn't have the same length as the benchmark"

    model_rec_paired_df = pd.merge(
        model_rec_df[cols_sel],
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

    if not by_year:
        model_rec_paired_df["year"] = 0

    paired_sum_df = (
        model_rec_paired_df.groupby("year")
        .agg(
            yield_model=("yield_model", "mean"),
            yield_diff=("yield_diff", "mean"),
            win=("win", "sum"),
            tie=("tie", "sum"),
            loss=("loss", "sum"),
            count=("yield_diff", "count"),
        )
        .reset_index()
    )

    # group = list(preds_agg_df.groupby(["id_trial", "year"]))[0][1]
    # group = preds_agg_df.groupby(["id_trial", "year"]).get_group(("1k728xwmyrahirah8vaugfxhmzf", 2020))
    metrics_df = (
        preds_agg_df.groupby(["id_trial", "year"])
        .apply(
            lambda group: pd.Series(
                {
                    "corr_rank": spearman_corr_grp(group),
                    "top_5_score": get_top_5_grp(group),
                    "top_10_score": get_top_10_grp(group),
                    "n": len(group),
                }
            ),
            include_groups=False,
        )
        .reset_index()
        .sort_values("n", ascending=True)
    )

    if not by_year:
        metrics_df["year"] = 0

    metrics_sum_df = (
        metrics_df.groupby("year")[["corr_rank", "top_5_score", "top_10_score"]]
        .mean()
        .reset_index()
    )
    metrics_sum_df = pd.merge(paired_sum_df, metrics_sum_df)

    metrics_sum_df[
        ["yield_model", "yield_diff", "corr_rank", "top_5_score", "top_10_score"]
    ] = (
        metrics_sum_df[
            ["yield_model", "yield_diff", "corr_rank", "top_5_score", "top_10_score"]
        ]
        .astype(float)
        .round(2)
    ).copy()

    if not by_year:
        metrics_sum_df.drop("year", axis=1, inplace=True)
    return model_rec_paired_df, metrics_sum_df




def get_parameters_from_args_str(args_str):
    """
    Each models use their optimal parameters (variables, loss function, etc). They are stored in a dictionary
    here and this function loads them.
    """

    # Convert dictionary to DataFrame
    parameters_df = pd.DataFrame({"args_str": [args_str]})

    cols_args = [
        "model",
        "num_features",
        "cat_features",
        "y_var",
        "loss_func",
        "agg_train_set",
        "depth",
        "trees",
    ]
    parameters_df[cols_args] = parameters_df["args_str"].str.split("+", expand=True)

    # Extract the values from the columns as a list
    num_features = parameters_df["num_features"].apply(lambda x: x.split("-")).iloc[0]
    cat_features = parameters_df["cat_features"].apply(lambda x: x.split("-")).iloc[0]
    y_var = parameters_df["y_var"].values[0]
    loss_func = parameters_df["loss_func"].values[0]
    return y_var, loss_func, num_features, cat_features


def compare_benchmarks(features_agg_df, crop, sub_dir, update=False):
    """
    Compares a few non-model benchmarks and initiates the methods_sum_df, where we will add
    additional models to compare their performance
    """
    file_path1 = f"/depot/ciampitti/data/mandrini/seed_rec_article/data/{crop}/{sub_dir}/benchmark/ranking_scn.parquet"
    file_path2 = f"/depot/ciampitti/data/mandrini/seed_rec_article/data/{crop}/{sub_dir}/benchmark/benchmark_rec.parquet"
    file_path3 = f"/depot/ciampitti/data/mandrini/seed_rec_article/data/{crop}/{sub_dir}/benchmark/model_recs_all.parquet"
    file_path4 = f"/depot/ciampitti/data/mandrini/seed_rec_article/data/{crop}/{sub_dir}/benchmark/methods_sum.parquet"

    if update:        
        model_rec_ls = list()
        # Benchmark using yield for each scenario----------------------------------------------------------
        y_var = "yield_kg_ha"
        ranking_scn_df, preds_agg_df, benchmark_rec_df = (
            get_benchmark_recommendation_scn_loyo(features_agg_df, y_var=y_var)
        )

        cols_set = ["method", "group", "choice"]
        benchmark_rec_df[cols_set] = ("benchmark", "scn", y_var)
        model_rec_ls.append(benchmark_rec_df)

        test_num = abs(
            len(
                features_agg_df.loc[
                    features_agg_df["scn_selected"] == 1, "id_trial"
                ].unique()
            )
            - len(benchmark_rec_df["id_trial"].unique())
        )
        print(f"There are {test_num} missing trials in the benchmark")

        if False:
            features_agg_df.loc[
                ~(
                    features_agg_df["id_trial"].isin(
                        benchmark_rec_df["id_trial"].unique()
                    )
                ),
                "id_trial",
            ].value_counts()

            test_df = (
                features_agg_df.loc[
                    (features_agg_df["scn_selected"] == 1)
                    & (features_agg_df["seen"] == 1)
                ]
                .groupby("id_trial")["product_brand"]
                .nunique()
                .reset_index(name="product_cnt")
            )
            test_df = test_df.loc[test_df["product_cnt"] >= 5]
            test_df.loc[
                ~test_df["id_trial"].isin(benchmark_rec_df["id_trial"].unique())
            ]

            filter_v = {
                "id_trial": "1164360_23_RETEST",
                # "state_abbv": "IN",
                # "product_brand": "pioneer_p1380"
            }
            features_agg_df.loc[
                (features_agg_df[list(filter_v)] == pd.Series(filter_v)).all(axis=1)
            ]

        # Benchmark using yield for the whole country----------------------------------------------------------
        ranking_country_df, preds_agg_df, benchmark_country_rec_df = (
            get_benchmark_recommendation_country_loyo(features_agg_df, y_var=y_var)
        )

        cols_set = ["method", "group", "choice"]
        benchmark_country_rec_df[cols_set] = ("benchmark", "country", y_var)
        model_rec_ls.append(benchmark_country_rec_df)

        # Ex-Post Models----------------------------------------------------------
        # Use preds_agg_df, so it only has the trials and products for which we made
        # predictions
        expost_rec_df = get_expost_recommendations(preds_agg_df)
        expost_rec_df.rename({"yield_kg_ha": "yield_model"}, axis=1, inplace=True)
        model_rec_ls.append(expost_rec_df)

        # Summarize ----------------------------------------------------------
        model_recs_all_df = pd.concat(
            model_rec_ls,
            ignore_index=True,
        )

        # Get Metrics (Benchmark comparisson and Ranking) ----------------------------------------------------------
        metrics_ls = list()
        for (method, group, choice), model_rec_df in model_recs_all_df.groupby(
            ["method", "group", "choice"]
        ):
            # print(f"{method} {group} {choice}")
            # We are using the benchmark preds as filler
            paired_tmp, metrics_sum_tmp = get_metrics_run(
                benchmark_rec_df, model_rec_df, preds_agg_df, by_year=False
            )
            metrics_sum_tmp[cols_set] = (method, group, choice)
            metrics_ls.append(metrics_sum_tmp)

        methods_sum_df = pd.concat(metrics_ls, ignore_index=True)
        methods_sum_df.sort_values("yield_model", inplace=True, ascending=False)

        # Define the new column order
        new_column_order = cols_set + [
            col for col in methods_sum_df.columns if col not in cols_set
        ]

        # Reorder the DataFrame columns
        methods_sum_df = methods_sum_df.reindex(columns=new_column_order)

        # Make the ranking metrics nan for the ex-post methods since they don't have a ranking (we use a filler)
        methods_sum_df.loc[
            methods_sum_df["method"] != "benchmark",
            ["corr_rank", "top_5_score", "top_10_score"],
        ] = np.nan
        display(methods_sum_df)
        check_and_make_directory(file_path1)
        ranking_scn_df.to_parquet(file_path1)
        benchmark_rec_df.to_parquet(file_path2)
        model_recs_all_df.to_parquet(file_path3)
        methods_sum_df.to_parquet(file_path4)
    else:
        ranking_scn_df = pd.read_parquet(file_path1)
        benchmark_rec_df = pd.read_parquet(file_path2)
        model_recs_all_df = pd.read_parquet(file_path3)
        methods_sum_df = pd.read_parquet(file_path4)

    return ranking_scn_df, benchmark_rec_df, model_recs_all_df, methods_sum_df


def add_to_methods_table(metrics_sum_df, methods_sum_df):
    methods_sum_tmp = (
        pd.concat([methods_sum_df, metrics_sum_df], ignore_index=True)
        .drop_duplicates(["method", "group", "choice"], keep="last")
        .sort_values("yield_model", ascending=True)
    )
    display(methods_sum_tmp)
    return methods_sum_tmp


def methods_to_gsheet(methods_sum_df, gsheet_obj, sheet_id, sub_dir):
    if sub_dir == "icpt":
        range_id = "icpt_visualize!M25"  # Tab
        clear_range_id = f"{range_id}:W40"
    if sub_dir == "multi_source":
        if irrigate == 0:
            range_id = "sc_visualize!M25"  # Tab
            clear_range_id = f"{range_id}:W40"
        if irrigate == 1:
            range_id = "sc_visualize!AA25"  # Tab
            clear_range_id = f"{range_id}:AL40"
    response = pd_to_gsheets(
        methods_sum_df,
        gsheet_obj,
        sheet_id,
        range_id,
        clear_sheet=True,
        clear_range_id=clear_range_id,
        chunk_size=3000,
        verbose=True,
    )


if False:
    # Assign each key-value pair in args_dict to a local variable
    for key, value in args_dict.items():
        locals()[key] = value


def cb_explore_predictions_scratch(features_agg_df):

    y_var = "yield_rel"
    cat_features = ["product_brand", "rm_zone"]
    num_features = ["iacornsr"]
    aggregate_train_set = "features"
    y_vars = list(set([y_var, "yield_kg_ha"]))

    params_dict = {"loss_function": "RMSE", "depth": 2, "iterations": 100}

    model_pip = cb.CatBoostRegressor(
        cat_features=cat_features,
        logging_level="Silent",
        allow_writing_files=False,
        random_seed=42,
        **params_dict,
    )

    # Preprocess the dataframe
    train_df = features_agg_df.copy()

    if aggregate_train_set in ["reps", "features"]:
        cols_value = list(set([y_var, "yield_kg_ha"]))

        # Always aggregate the reps first:
        cols_grp2 = ["id_loc", "id_trial", "year"] + num_features + cat_features
        train_df = train_df.groupby(cols_grp2)[cols_value].mean().reset_index()

        # If necessary aggregate again by features
        if aggregate_train_set == "features":
            cols_grp3 = cat_features + num_features  # average same features
            train_df = train_df.groupby(cols_grp3)[cols_value].mean().reset_index()

    # popular_hyb_df = (
    #     features_agg_df.groupby(["rm_zone", "product_brand", "rm"])
    #     .agg(trial_cnt=("id_trial", "nunique"), yield_kg_ha=("yield_kg_ha", "mean"))
    #     .sort_values("trial_cnt", ascending=False)
    #     .reset_index()
    # )
    # popular_hyb_df = (
    #     popular_hyb_df
    #     .groupby("rm_zone")
    #     .head(1)
    #     .groupby("rm_zone").sample(1)
    #     .reset_index(drop=True)
    # )
    popular_hyb_df = (
        features_agg_df.groupby(["product_brand", "rm"])
        .agg(
            trial_cnt=("id_trial", "nunique"),
            yield_kg_ha=("yield_kg_ha", "mean"),
            rm_zone_cnt=("rm_zone", "nunique"),
        )
        .sort_values("trial_cnt", ascending=False)
        .reset_index()
    )
    popular_hyb_df = (
        popular_hyb_df.loc[popular_hyb_df["rm_zone_cnt"] == 3]
        .head(1)
        .reset_index(drop=True)
    )

    model_pip.fit(
        X=train_df[cat_features + num_features],
        y=train_df[y_var],
    )

    exp_df = pd.DataFrame(
        {
            "iacornsr": np.linspace(
                train_df["iacornsr"].min(), train_df["iacornsr"].max(), 30
            )
        }
    )

    toy_df = pd.merge(popular_hyb_df[["product_brand", "rm"]], exp_df, how="cross")

    zones_df = pd.DataFrame({"rm_zone": [107, 111, 115]})
    toy_df = pd.merge(zones_df, toy_df, how="cross")

    # toy_df = pd.merge(popular_hyb_df.drop("rm_zone", axis=1), exp_df, how="cross")

    toy_df["yield_pred"] = model_pip.predict(
        toy_df[cat_features + num_features],
    )

    train_filt = pd.merge(train_df, popular_hyb_df[["product_brand"]])

    (
        ggplot(aes(x="iacornsr", color="product_brand"))
        + geom_line(toy_df, aes(y="yield_pred"))
        + geom_point(train_filt, aes(y=y_var))
        + facet_grid("~rm_zone")
        + theme_ff()
        + theme(legend_position="bottom")
    )


def get_ranking_year(crop, sub_dir, features_agg_df):
    y_var = "yield_gap"
    cat_features = ["product_brand", "rm_zone"]
    num_features = ["rm", "iacornsr", "prcp_M1_4"]
    aggregate_train_set = "features"

    params_dict = {"loss_function": "MAE", "iterations": 100, "depth": 6}

    model_pip = cb.CatBoostRegressor(
        cat_features=cat_features,
        logging_level="Silent",
        allow_writing_files=False,
        random_seed=42,
        **params_dict,
    )

    # Preprocess the dataframe
    location_name = "Ames"
    train_df = features_agg_df.loc[
        features_agg_df["location_name"] != location_name
    ].copy()

    if aggregate_train_set in ["reps", "features"]:
        cols_value = list(set([y_var, "yield_kg_ha"]))

        # Always aggregate the reps first:
        cols_grp2 = list(
            set(["id_loc", "id_trial", "year"] + num_features + cat_features)
        )
        train_df = train_df.groupby(cols_grp2)[cols_value].mean().reset_index()

        # If necessary aggregate again by features
        if aggregate_train_set == "features":
            cols_grp3 = cat_features + num_features  # average same features
            train_df = train_df.groupby(cols_grp3)[cols_value].mean().reset_index()

    # popular_hyb_df = (
    #     features_agg_df.groupby(["rm_zone", "product_brand", "rm"])
    #     .agg(trial_cnt=("id_trial", "nunique"), yield_kg_ha=("yield_kg_ha", "mean"))
    #     .sort_values("trial_cnt", ascending=False)
    #     .reset_index()
    # )
    # popular_hyb_df = (
    #     popular_hyb_df
    #     .groupby("rm_zone")
    #     .head(1)
    #     .groupby("rm_zone").sample(1)
    #     .reset_index(drop=True)
    # )

    model_pip.fit(
        X=train_df[cat_features + num_features],
        y=train_df[y_var],
    )
    plot_feature_importances(model_pip)

    location_name = "Ames"
    cat_features_static = [i for i in cat_features if i not in ["product_brand", "rm"]]
    num_features_static = [
        i
        for i in num_features
        if i not in feat_dict["weather_monthly"] + feat_dict["genetics"]
    ]

    info_df = features_agg_df.loc[
        features_agg_df["location_name"] == location_name,
        ["id_loc", "plant_doy"] + cat_features_static + num_features_static,
    ].drop_duplicates()

    # The same location can have different fields. Select one of them
    info_df = info_df.iloc[[0]]

    # Add seen products
    # seen_combinations = train_df.loc[
    #     train_df["rm_zone"].isin(info_df["rm_zone"]), ["product_brand", "rm"]
    # ].drop_duplicates()
    seen_combinations = get_seen_combinations(train_df, crop)
    expanded_df1 = pd.merge(info_df, seen_combinations, how="cross")

    # Add Weather
    weather_df = pd.read_parquet(
        f"/usr/local/tmp/features/processed/{sub_dir}/weather.parquet"
    )
    weather_df["prcp_M1_4"] = weather_df.filter(regex=r"prcp_M\d{1}$").sum(axis=1)
    weather_df["srad_sum_M1_4"] = weather_df.filter(regex=r"srad_sum_M\d{1}$").sum(
        axis=1
    )
    cols_weather1 = ["id_loc", "plant_doy", "year", "rm"]
    cols_weather2 = [
        i for i in num_features if i in weather_df.columns and i not in cols_weather1
    ]
    cols_weather = cols_weather1 + cols_weather2
    weather_loc_df = weather_df.loc[
        (weather_df["id_loc"].isin(info_df["id_loc"]))
        & weather_df["plant_doy"].isin(info_df["plant_doy"]),
        cols_weather,
    ]
    # Perform the merge operation
    expanded_df2 = pd.merge(expanded_df1, weather_loc_df, how="left")

    expanded_df2["yield_pred"] = model_pip.predict(
        expanded_df2[cat_features + num_features],
    )

    # prod_sel = (
    #     expanded_df2.groupby("product_brand")["yield_pred"]
    #     .mean()
    #     .sort_values(ascending=False)
    #     .reset_index()
    #     .loc[::25, "product_brand"].values
    # )
    # expanded_filt = expanded_df2.loc[expanded_df2["product_brand"].isin(prod_sel)]
    prod_sel = (
        expanded_df2.groupby("product_brand")["yield_pred"]
        .mean()
        .sort_values(ascending=False)
        .reset_index()
        .head(5)
    )
    expanded_filt = expanded_df2.loc[
        expanded_df2["product_brand"].isin(prod_sel["product_brand"])
    ]
    expanded_top10_df = (
        expanded_df2.sort_values("yield_pred", ascending=False).groupby("year").head(10)
    )

    g = (
        ggplot()
        + geom_point(
            expanded_top10_df,
            aes(x="year", y="yield_pred"),
            size=0.1,
            color=DAG_GREEN,
        )
        + geom_line(expanded_filt, aes(x="year", y="yield_pred", color="product_brand"))
        + labs(
            title="Ranking by Year",
            x="",
            y="Pred. Yield Gap (kg/ha)",
        )
        + scale_color_manual(values=DAG_palette)
        + scale_x_continuous(breaks=expanded_df2["year"].unique())
        + theme_ff()
        + theme(
            dpi=300,
            legend_position="none",
            figure_size=(5, 4),
        )
    )
    display(g)
    g.save(
        f"/depot/ciampitti/data/mandrini/seed_rec_article/figures/{crop}/{sub_dir}/pred_ranking_by_year_{irrigate}.png",
        dpi=300,
    )


def get_ranking_soil(crop, sub_dir, features_agg_df):
    y_var = "yield_gap"
    cat_features = ["product_brand", "rm_zone"]
    num_features = ["rm", "iacornsr"]
    aggregate_train_set = "features"

    params_dict = {"loss_function": "MAE", "iterations": 100, "depth": 6}

    model_pip = cb.CatBoostRegressor(
        cat_features=cat_features,
        logging_level="Silent",
        allow_writing_files=False,
        random_seed=42,
        **params_dict,
    )

    # Preprocess the dataframe
    location_name = "Ames"
    train_df = features_agg_df.loc[
        features_agg_df["location_name"] != location_name
    ].copy()

    if aggregate_train_set in ["reps", "features"]:
        cols_value = list(set([y_var, "yield_kg_ha"]))

        # Always aggregate the reps first:
        cols_grp2 = list(
            set(["id_loc", "id_trial", "year"] + num_features + cat_features)
        )
        train_df = train_df.groupby(cols_grp2)[cols_value].mean().reset_index()

        # If necessary aggregate again by features
        if aggregate_train_set == "features":
            cols_grp3 = cat_features + num_features  # average same features
            train_df = train_df.groupby(cols_grp3)[cols_value].mean().reset_index()

    model_pip.fit(
        X=train_df[cat_features + num_features],
        y=train_df[y_var],
    )
    plot_feature_importances(model_pip)

    location_name = "Ames"
    cat_features_static = [
        i for i in cat_features if i not in ["product_brand", "rm", "year"]
    ]
    soil_var_test = "iacornsr"
    num_features_static = [
        i
        for i in num_features
        if i
        not in feat_dict["weather_monthly"] + feat_dict["genetics"] + [soil_var_test]
    ]

    info_df = features_agg_df.loc[
        features_agg_df["location_name"] == location_name,
        list(
            set(
                ["id_loc", "plant_doy", "rm_zone"]
                + cat_features_static
                + num_features_static
            )
        ),
    ].drop_duplicates()

    # The same location can have different fields. Select one of them
    info_df = info_df.iloc[[0]]

    # Add seen products
    # seen_combinations = train_df.loc[
    #     # train_df["rm_zone"].isin(info_df["rm_zone"]),
    #     :,
    #     ["product_brand", "rm"],
    # ].drop_duplicates()
    seen_combinations = get_seen_combinations(train_df, crop)
    expanded_df1 = pd.merge(info_df, seen_combinations, how="cross")

    # Add Weather
    weather_df = pd.read_parquet(
        f"/usr/local/tmp/features/processed/{sub_dir}/weather.parquet"
    )
    cols_weather1 = ["id_loc", "plant_doy", "year", "rm"]
    cols_weather2 = [
        i for i in num_features if i in weather_df.columns and i not in cols_weather1
    ]
    cols_weather = cols_weather1 + cols_weather2
    # Choose one year for the weather
    year_weather = 2021
    weather_loc_df = weather_df.loc[
        (weather_df["id_loc"].isin(info_df["id_loc"]))
        & (weather_df["plant_doy"].isin(info_df["plant_doy"]))
        & (weather_df["year"] == year_weather),
        cols_weather,
    ]
    # Perform the merge operation
    expanded_df2 = pd.merge(expanded_df1, weather_loc_df, how="left")

    # Add soil changing variable
    soil_toy_df = pd.DataFrame({soil_var_test: np.linspace(70, 90, 5)})
    # Perform the merge operation
    expanded_df3 = pd.merge(expanded_df2, soil_toy_df, how="cross")

    expanded_df3["yield_pred"] = model_pip.predict(
        expanded_df3[cat_features + num_features],
    )

    # prod_sel = (
    #     expanded_df2.groupby("product_brand")["yield_pred"]
    #     .mean()
    #     .sort_values(ascending=False)
    #     .reset_index()
    #     .loc[::25, "product_brand"].values
    # )
    # expanded_filt = expanded_df2.loc[expanded_df2["product_brand"].isin(prod_sel)]
    prod_sel = (
        expanded_df3.drop_duplicates(
            subset=num_features + ["yield_pred"]
        )  # some RM get exact same predictions. Drop duplicates
        .groupby(["product_brand", "rm"])["yield_pred"]
        .mean()
        .sort_values(ascending=False)
        .reset_index()
        .head(5)
    )
    expanded_filt = expanded_df3.loc[
        expanded_df3["product_brand"].isin(prod_sel["product_brand"])
    ]
    expanded_top10_df = (
        expanded_df3.sort_values("yield_pred", ascending=False)
        .groupby(soil_var_test)
        .head(10)
    )

    g = (
        ggplot()
        + geom_point(
            expanded_top10_df,
            aes(x=soil_var_test, y="yield_pred"),
            size=0.1,
            color=DAG_GREEN,
        )
        + geom_line(
            expanded_filt, aes(x=soil_var_test, y="yield_pred", color="product_brand")
        )
        + labs(
            title="Ranking by PI",
            x="IA Productivity Index",
            y="Pred. Yield Gap (kg/ha)",
        )
        + scale_color_manual(values=DAG_palette)
        + scale_x_continuous(breaks=expanded_df3[soil_var_test].unique())
        + theme_ff()
        + theme(
            dpi=300,
            legend_position="none",
            figure_size=(5, 4),
        )
    )
    display(g)
    g.save(
        f"/depot/ciampitti/data/mandrini/seed_rec_article/figures/{crop}/{sub_dir}/pred_ranking_by_pi_{irrigate}.png",
        dpi=300,
    )


def cb_explore_predictions_iteration(
    train_df,
    test_df,
):

    popular_hyb_df = (
        train_df.groupby(["rm_zone", "product_brand", "rm"])
        .agg(trial_cnt=("id_trial", "nunique"), yield_kg_ha=("yield_kg_ha", "mean"))
        .sort_values("trial_cnt", ascending=False)
        .reset_index()
    )
    popular_hyb_df = (
        popular_hyb_df.loc[popular_hyb_df["trial_cnt"] > 2]
        # .groupby("rm_zone")
        .head(1).reset_index(drop=True)
    )

    num_features
    cat_features

    # Add iacornsr
    exp_df = pd.DataFrame(
        {
            "iacornsr": np.linspace(
                train_df["iacornsr"].min(), train_df["iacornsr"].max(), 30
            )
        }
    )

    # Add Product
    toy_df = pd.merge(popular_hyb_df, exp_df, how="cross")

    # Add RM Zone
    # exp_df = pd.DataFrame({"rm_zone": [107, 111, 115]})
    # toy_df = pd.merge(popular_hyb_df.drop("rm_zone", axis=1), exp_df, how="cross")

    # Add prcp_M4
    toy_df["prcp_M4"] = train_df["prcp_M4"].mean()

    toy_df["yield_pred"] = model_pip.predict(
        toy_df[cat_features + num_features],
    )

    train_filt = pd.merge(train_df, popular_hyb_df[["product_brand", "rm_zone"]])

    (
        ggplot(aes(x="iacornsr", color="product_brand"))
        + geom_line(toy_df, aes(y="yield_pred"))
        + geom_point(train_filt, aes(y=y_var))
    )


def assert_yields_agg(model_rec_df, preds_agg_df, features_agg_df):
    test_df1 = pd.merge(
        preds_agg_df.loc[
            preds_agg_df["set"] == "test"
        ],  # if aggregation is features, the train set is bad
        features_agg_df[["product_brand", "id_trial", "yield_kg_ha"]].rename(
            {"yield_kg_ha": "yield_test"}, axis=1
        ),
        how="left",
    )
    assert all(
        abs(test_df1["yield_kg_ha"] - test_df1["yield_test"]) < 0.1
    ), "Something is wrong with the yields aggregation"

    # Check that yields are right (model_rec) ------------------------------------
    test_df2 = pd.merge(
        model_rec_df,
        features_agg_df[["product_brand", "id_trial", "yield_kg_ha"]].rename(
            {"yield_kg_ha": "yield_test"}, axis=1
        ),
        how="left",
    )

    assert all(
        abs(test_df2["yield_model"] - test_df2["yield_test"]) < 0.1
    ), "Something is wrong with the yields aggregation"


if False:
    # y_var="yield_gap"
    early_stop = False


def get_recommendations_cv(
    model_pip,
    preprocessed_df,
    features_agg_df,
    y_var="yield_gap",
    cat_features=None,
    num_features=None,
    show_plot=True,
    sub_dir=None,
    early_stop=False,
):
    """
    For Catboost we need to keep track of categorical columns
    """
    y_vars = list(set(["yield_obs", "yield_kg_ha"]))
    cols_keep_preds = [
        "set",
        "iteration",
        "seen",
        "scn_selected",
        "id_loc",
        "id_trial",
        "state_abbv",
        "rm_zone",
        "year",
        "product_brand",
        "yield_pred",
        "train_size",
        "tree_cnt_",
    ] + y_vars
    cols_drop = ["year", "id_loc", "id_trial"] + y_vars

    cols_grp1 = ["year"]

    # Rename yield so we can export different y_vars in the same columns
    preprocessed_df = preprocessed_df.copy()
    preprocessed_df["yield_obs"] = preprocessed_df[y_var].copy()
    if y_var != "yield_kg_ha":
        preprocessed_df.drop(y_var, axis=1, inplace=True)
    # Reset index of the preprocessed dataframe
    preprocessed_df.reset_index(drop=True, inplace=True)

    if False:
        # LOYO
        group_keys = (2022,)
        test_df = (
            preprocessed_df.groupby(cols_grp1)
            .get_group(group_keys)
            .reset_index(drop=True)
        )
        # Get the first group
        grouped_df = preprocessed_df.groupby(cols_grp1)
        group_keys = (list(grouped_df.groups.keys())[2],)
        test_df = grouped_df.get_group(group_keys)

    preds_ls = list()
    feat_imp_ls = list()
    iteration_count = 0
    for group_keys, test_df in preprocessed_df.groupby(cols_grp1):
        iteration_count += 1
        # print(iteration_count)
        # Initialize mask for the training set as True
        train_mask = pd.Series([True] * len(preprocessed_df))

        # Unpack the group keys and construct the mask
        for col, key in zip(cols_grp1, group_keys):
            train_mask &= preprocessed_df[col] != key

        # Filter the training set
        train_df = preprocessed_df[train_mask].copy()

        # Filter only seen combinations
        train_df, test_df = filter_seen_combinations(
            train_df, test_df, process_type="loyo"
        )

        if len(train_df) == 0 | len(test_df) == 0:
            print(
                f"Skipping iteration {iteration_count} due to empty train or test set after filtering."
            )
            continue

        if early_stop:  #
            # 1- Using Full test set
            # eval_df = test_df.copy()
            # eval_set = (eval_df[cat_features + num_features], eval_df["yield_obs"])

            # 2- Using unused test set
            # test_df.reset_index(drop=True, inplace=True)
            # test_sel_df = filter_preds(test_df, process_type="loyo")
            # eval_df = test_df.loc[~test_df.index.isin(test_sel_df.index)]
            # test_df = test_sel_df.copy()
            # del test_sel_df

            # 3- Train set sample
            trials_ls = list(train_df["id_trial"].unique())
            sample_size = int(len(trials_ls) * 0.15)
            eval_trials = random.sample(trials_ls, sample_size)
            eval_df = train_df.loc[train_df["id_trial"].isin(eval_trials)].copy()
            eval_set = (eval_df[cat_features + num_features], eval_df["yield_obs"])
            train_df = train_df.loc[~train_df["id_trial"].isin(eval_trials)].copy()
        else:
            eval_set = None

        # Save Train Size
        train_size_df = (
            train_df.groupby("product_brand").size().reset_index(name="train_size")
        )

        if isinstance(model_pip, cb.CatBoostRanker):
            group_col = "id_trial"
            # Pool for training
            train_pool = cb.Pool(
                data=train_df[num_features + cat_features],
                label=train_df["yield_obs"],
                group_id=train_df[group_col],
                cat_features=cat_features,
            )

            # Pool for testing
            test_pool = cb.Pool(
                data=test_df[num_features + cat_features],
                label=test_df["yield_obs"],
                group_id=test_df[group_col],
                cat_features=cat_features,
            )
            model_pip.fit(train_pool, eval_set=test_pool, plot=False)
            train_df["yield_pred"] = model_pip.predict(train_pool)
            test_df["yield_pred"] = model_pip.predict(test_pool)

            if True:  # Save feature importance
                feature_importance_tmp = plot_feature_CatBoostRanker(
                    model_pip, train_pool, show_plot=True
                )
                feature_importance_tmp["iteration"] = iteration_count
                feat_imp_ls.append(feature_importance_tmp)
        else:
            if isinstance(model_pip, cb.CatBoostRegressor):
                model_pip.fit(
                    X=train_df[
                        cat_features + num_features
                    ],  # .drop(columns=cols_drop, errors="ignore"),
                    y=train_df["yield_obs"],
                    eval_set=eval_set,
                    plot=False,
                )
                cols_pred = cat_features + num_features

                if show_plot & (iteration_count == 1):
                    feature_importance_df = plot_feature_importances(
                        model_pip, show_plot=show_plot
                    )
                    feature_importance_df
                    if False:
                        # Explore model (not necesarily this model, but I put all these functions here)
                        cb_learning_rate(
                            model_pip, train_df, test_df, cols_drop, "yield_obs"
                        )
                        cb_tunning3()
                        cb_feature_imp_on_testing_set()
                        cb_explore_predictions
            else:
                # Sklearn
                model_pip.fit(
                    train_df.drop(columns=["yield_obs"]), train_df["yield_obs"]
                )

                # Use all the columns, as the pipeline filters the right ones
                cols_pred = train_df.columns

            # Make predictions (for not pooled cases)
            train_df["yield_pred"] = model_pip.predict(train_df[cols_pred])
            test_df["yield_pred"] = model_pip.predict(test_df[cols_pred])

        if False:  # Save feature importance
            feature_importance_tmp = plot_feature_importances(
                model_pip, show_plot=False
            )
            feature_importance_tmp["iteration"] = iteration_count
            feat_imp_ls.append(feature_importance_tmp)

        # Make predictions for training year -----------------------------
        # plot_obs_vs_pred(train_df, x_var=y_var, y_var="yield_pred")
        train_df = pd.merge(train_df, train_size_df, how="left")
        train_df["set"] = "train"
        train_df["iteration"] = iteration_count
        preds_ls.append(train_df[train_df.columns.intersection(cols_keep_preds)])

        # Make predictions for testing year ------------------------------
        # Explore preds
        # cb_explore_predictions_iteration(train_df, test_df, cols_drop)
        # cb_explore_predictions
        # plot_obs_vs_pred(test_df, x_var=y_var, y_var="yield_pred")
        test_df = pd.merge(test_df, train_size_df, how="left")
        test_df["tree_cnt_"] = model_pip.tree_count_
        test_df["set"] = "test"
        test_df["iteration"] = iteration_count
        preds_ls.append(test_df[cols_keep_preds])

    # Merge feature importance ---------------------------------------------
    if False:  # Explore feature importance
        feature_importance_df = pd.concat(feat_imp_ls, ignore_index=True)
        # Check the important features
        feature_importance_df["rank"] = feature_importance_df.groupby(
            "iteration"
        ).cumcount()

        feat_imp_sum = (
            feature_importance_df.groupby("feature")
            .agg(
                rank_mean=("rank", "mean"),
                rank_min=("rank", "min"),
                rank_max=("rank", "max"),
                rank_std=("rank", "std"),
            )
            .sort_values("rank_mean", ascending=True)
            .reset_index()
        )
        feat_imp_sum["type"] = feat_imp_sum["feature"].apply(
            lambda x: (
                "cat" if x in cat_features else "num" if x in num_features else "other"
            )
        )
        display(feat_imp_sum)
        feat_imp_sum.loc[feat_imp_sum["type"] == "num"].head(10)["feature"].values

    # Merge all predictions ---------------------------------------------
    preds_df = pd.concat(preds_ls, ignore_index=True)
    preds_agg_df = preds_df.copy()
    preds_agg_df = filter_preds(preds_agg_df, process_type="loyo")

    preds_agg_df["product_brand"].value_counts()

    preds_agg_df.loc[
        (preds_agg_df["set"] == "test")
        & (preds_agg_df["product_brand"] == "fourstar_6d47")
        & (preds_agg_df["iteration"] == 9)
    ]

    # Get the chosen product for each loc_id -----------------------------
    cols_grp = [i for i in preds_df.columns if "yield_" not in i]
    model_rec_df = (
        preds_agg_df.loc[preds_agg_df["set"] == "test"]
        .sort_values("yield_pred", ascending=False)
        .groupby(["id_loc", "id_trial", "year"])
        .head(1)
        .rename({"yield_kg_ha": "yield_model"}, axis=1)
        .reset_index(drop=True)
    )

    model_rec_df = model_rec_df[
        ["id_loc", "id_trial", "year", "product_brand", "yield_model", "train_size"]
    ].copy()

    # Check that yields are right (preds) ------------------------------------
    assert_yields_agg(model_rec_df, preds_agg_df, features_agg_df)

    # Get metrics ----------------------------------------------------
    # When aggregation is by features, the year is missing. Fill it
    preds_agg_df["year"] = preds_agg_df["year"].fillna(9999)
    rmse_set_year_df = (
        preds_agg_df.groupby(["set", "year"])
        .apply(
            lambda group: root_mean_squared_error(
                group["yield_obs"], group["yield_pred"]
            ),
            include_groups=False,
        )
        .reset_index(name="rmse")
    )

    rmse_set_df = (
        preds_agg_df.groupby(["set"])
        .apply(
            lambda group: root_mean_squared_error(
                group["yield_obs"], group["yield_pred"]
            ),
            include_groups=False,
        )
        .reset_index(name="rmse")
    )

    return preds_agg_df, model_rec_df, rmse_set_year_df, rmse_set_df


# --------------------------------------------------------------
# Catboost Model Yield
# --------------------------------------------------------------


def check_variation(df, var):
    if var not in df.columns:
        return False

    v = df[var].copy()
    # Test: less than 50% are nan
    test1 = (v.isna().sum() / len(v)) < 0.5

    # Replace 0 pi by nan (iacorn has many 0 when missing)
    v = v.replace({"0": np.nan, 0: np.nan})
    # Test: some variation in values
    # test2 = v.std() > 0.1

    # Test: a few unique values
    test3 = len(v.unique()) > 10

    return test1 & test3


# df, y_var, features,num_feat_to_use =features_df.copy(), 'yield_kg_ha', "cb_selected",70
def preprocessing_cb(
    df,
    y_var="yield_kg_ha",
    features="all_num",
    cat_features=["product_brand"],
    check_var=True,
    num_feat_to_use=None,
    sub_dir=None,
):
    """
    Returns a pool dataset for catboost

    df (GeoDataFrame): with _x and _y columns for candidates
    test (bool): true if the data is for testing (unlabeled)

    Returns:
        cb.Pool
    """
    preprocessed_df = df.copy()

    if features == "all_num":
        x_vars = num_attribs_all

    elif features == "cb_selected":
        # Test fewer features
        file_path = f"/usr/local/tmp/features/processed/{sub_dir}/cb_feature_importance_{y_var}.parquet"
        cb_feature_importance = pd.read_parquet(file_path)

        selected_features_cb = cb_feature_importance.head(num_feat_to_use)

        x_vars = [i for i in selected_features_cb["feature"] if i not in cat_features]

        # x_vars = x_vars + ["ei_kg_ha"]

    elif isinstance(features, list):
        x_vars = features

    if check_var:
        x_vars2 = list()
        for var in x_vars:
            if check_variation(df, var):
                x_vars2.append(var)
    else:
        x_vars2 = list(x_vars)

    preprocessed_df[cat_features] = preprocessed_df[cat_features].astype(str)

    preprocessed_df["rm"] = preprocessed_df["rm"].astype("float")
    # Scale
    # preprocessed_df[x_vars2] = (preprocessed_df[x_vars2] - preprocessed_df[x_vars2].mean()) / preprocessed_df[x_vars2].std()
    # preprocessed_df[x_vars2].describe()

    # We need to keep yield_kg_ha for model performance. Later we filter the best product and we need to know the yield
    y_vars = list(set([y_var, "yield_kg_ha"]))

    preprocessed_df[x_vars2] = preprocessed_df[x_vars2].fillna(-999)
    preprocessed_df = preprocessed_df[
        [
            "id_loc",
            "id_trial",
            "year",
        ]
        + cat_features
        + y_vars
        + x_vars2
    ].copy()
    return preprocessed_df


def cb_feat_importance_training(features_agg_df, num_attribs_all, feat_dict):
    y_var = "yield_loss"

    cat_features = ["product_brand", "scenario"]
    num_features1 = list(set(num_attribs_all).difference(cat_features))

    # Use only static features
    weather_features_ls = [feat_dict[i] for i in feat_dict.keys() if "weather" in i]
    weather_features = [item for sublist in weather_features_ls for item in sublist]
    static_features = [i for i in num_features1 if i not in weather_features]

    for num_features in [num_features1, static_features]:
        params_dict = {"loss_function": "RMSE", "eval_metric": "RMSE", "depth": 6}

        model_pip = cb.CatBoostRegressor(
            cat_features=cat_features,
            logging_level="Silent",
            allow_writing_files=False,
            **params_dict,
        )

        # Preprocess the dataframe
        preprocessed_df = features_agg_df.copy()
        train_agg_df = (
            preprocessed_df.groupby(cat_features + num_features)[y_var]
            .mean()
            .reset_index()
        )
        model_pip.fit(
            X=train_agg_df[cat_features + num_features],
            y=train_agg_df[y_var],
        )
        feature_importance_df = plot_feature_importances(model_pip)


# --------------------------------------------------------------
# Perfomance Functions
# --------------------------------------------------------------


def cb_learning_rate_scratch(features_agg_df, sub_dir):
    check_var = False
    feat_to_train_df = features_agg_df.copy()
    y_var = "yield_gap"
    cat_features = ["product_brand", "scenario"]
    num_features = ["rm", "lat", "lon", "aws0_150", "nccpi3all"]
    num_feat_to_use = None
    y_vars = list(set([y_var, "yield_kg_ha"]))
    cols_drop = ["year", "id_loc", "id_trial"] + y_vars

    params_dict = {"loss_function": "RMSE", "eval_metric": "RMSE", "depth": 4}

    model_pip = cb.CatBoostRegressor(
        cat_features=cat_features,
        logging_level="Silent",
        allow_writing_files=False,
        **params_dict,
    )
    feat_to_train_df[num_features]
    # Preprocess the dataframe
    # preprocessed_df = preprocessing_cb(
    #     feat_to_train_df,
    #     y_var=y_var,
    #     features=num_features,
    #     cat_features=cat_features,
    #     check_var=check_var,
    #     num_feat_to_use=num_feat_to_use,
    #     sub_dir=sub_dir,
    # )
    preprocessed_df = feat_to_train_df.copy()
    preprocessed_df[cat_features] = preprocessed_df[cat_features].astype(str)

    # Define the GroupKFold cross-validator
    group_kfold = GroupKFold(n_splits=4)

    # Define the groups (the column used for grouping)
    groups = preprocessed_df["year"]

    # Prepare for storing results
    train_errors = []
    val_errors = []
    fold = 0
    for train_idx, val_idx in group_kfold.split(preprocessed_df, groups=groups):
        train_df = preprocessed_df.iloc[train_idx]
        test_df = preprocessed_df.iloc[val_idx]

        model_pip.fit(
            X=train_df[cat_features + num_features],
            y=train_df[y_var],
            eval_set=(test_df[cat_features + num_features], test_df[y_var]),
            use_best_model=True,
            plot=False,
        )

        # Get evaluation results for the current fold
        evals_result = model_pip.get_evals_result()
        train_errors.append(evals_result["learn"]["RMSE"])
        val_errors.append(evals_result["validation"]["RMSE"])

    # Calculate the mean and std of train and validation errors
    mean_train_error = np.mean(train_errors, axis=0)
    std_train_error = np.std(train_errors, axis=0)
    mean_val_error = np.mean(val_errors, axis=0)
    std_val_error = np.std(val_errors, axis=0)

    mean_val_error.argmin()

    # Plot the learning curves
    plt.figure(figsize=(10, 6))
    plt.plot(mean_train_error, label="Train RMSE", color="blue")
    plt.fill_between(
        range(len(mean_train_error)),
        mean_train_error - std_train_error,
        mean_train_error + std_train_error,
        alpha=0.2,
        color="blue",
    )
    plt.plot(mean_val_error, label="Validation RMSE", color="orange")
    plt.fill_between(
        range(len(mean_val_error)),
        mean_val_error - std_val_error,
        mean_val_error + std_val_error,
        alpha=0.2,
        color="orange",
    )
    plt.title("CatBoost Learning Curve")
    plt.xlabel("Iterations")
    plt.ylabel("RMSE")
    plt.legend()
    plt.show()


def cb_feature_imp_on_testing_set():
    import shap

    check_var = False
    feat_to_train_df = features_agg_df.copy()
    y_var = "yield_gap"
    features = ["rm", "iacornsr"]
    cat_features = ["product_brand", "rm_zone"]
    num_feat_to_use = None
    y_vars = list(set([y_var, "yield_kg_ha"]))
    cols_drop = ["year", "id_loc", "id_trial"] + y_vars

    params_dict = {"loss_function": "RMSE", "eval_metric": "RMSE", "depth": 1}

    model_pip = cb.CatBoostRegressor(
        cat_features=cat_features,
        logging_level="Silent",
        allow_writing_files=False,
        **params_dict,
    )

    # Preprocess the dataframe
    preprocessed_df = preprocessing_cb(
        feat_to_train_df,
        y_var=y_var,
        num_features=num_features,
        cat_features=cat_features,
        check_var=check_var,
        num_feat_to_use=num_feat_to_use,
        sub_dir=sub_dir,
    )

    # Define the GroupKFold cross-validator
    group_kfold = GroupKFold(n_splits=4)

    # Define the groups (the column used for grouping)
    groups = preprocessed_df["year"]

    # Prepare for storing results
    train_errors = []
    test_errors = []
    fold = 0
    feature_importances_test_set = pd.DataFrame()

    for train_idx, test_idx in group_kfold.split(preprocessed_df, groups=groups):
        X_train, X_test = preprocessed_df.iloc[train_idx].drop(
            columns=cols_drop
        ), preprocessed_df.iloc[test_idx].drop(columns=cols_drop)
        y_train, y_test = (
            preprocessed_df.iloc[train_idx][y_var],
            preprocessed_df.iloc[test_idx][y_var],
        )

        model_pip.fit(
            X=X_train,
            y=y_train,
            eval_set=(X_test, y_test),
            use_best_model=True,
            plot=False,
        )

        # Explain model predictions using SHAP values
        explainer = shap.Explainer(model)
        shap_values = explainer(X_test)

        # Get mean absolute SHAP values for the test set
        fold_importances = pd.DataFrame(
            {
                "feature": X_test.columns,
                f"fold_{fold}_importance": np.abs(shap_values.values).mean(axis=0),
            }
        )

        feature_importances_test_set = pd.concat(
            [feature_importances_test_set, fold_importances], axis=1
        )

        # Get evaluation results for the current fold
        evals_result = model_pip.get_evals_result()
        train_errors.append(evals_result["learn"]["RMSE"])
        test_errors.append(evals_result["validation"]["RMSE"])

    # Calculate the mean and std of train and validation errors
    mean_train_error = np.mean(train_errors, axis=0)
    std_train_error = np.std(train_errors, axis=0)
    mean_test_error = np.mean(test_errors, axis=0)
    std_test_error = np.std(test_errors, axis=0)

    # Plot the learning curves
    plt.figure(figsize=(10, 6))
    plt.plot(mean_train_error, label="Train RMSE", color="blue")
    plt.fill_between(
        range(len(mean_train_error)),
        mean_train_error - std_train_error,
        mean_train_error + std_train_error,
        alpha=0.2,
        color="blue",
    )
    plt.plot(mean_test_error, label="Validation RMSE", color="orange")
    plt.fill_between(
        range(len(mean_test_error)),
        mean_test_error - std_test_error,
        mean_test_error + std_test_error,
        alpha=0.2,
        color="orange",
    )
    plt.title("CatBoost Learning Curve")
    plt.xlabel("Iterations")
    plt.ylabel("RMSE")
    plt.legend()
    plt.show()


def cb_tunning3():
    import optuna

    # Define the objective function
    def objective(trial):
        param = {
            "iterations": trial.suggest_int("iterations", 10, 1000),
            "depth": trial.suggest_int("depth", 2, 10),
            "learning_rate": trial.suggest_uniform("learning_rate", 0.01, 0.3),
            "random_strength": trial.suggest_int("random_strength", 1, 10),
            "bagging_temperature": trial.suggest_uniform("bagging_temperature", 0, 1),
            "border_count": trial.suggest_int("border_count", 32, 255),
        }
        model_pip = cb.CatBoostRegressor(
            **param,
            cat_features=cat_features,
            loss_function=loss_function,
            logging_level="Silent",
            allow_writing_files=False,
        )

        # Initialize the model
        # catboost_model = CatBoostRegressor(**param, logging_level="Silent")

        # Fit the model
        model_pip.fit(
            X=train_df.drop(columns=cols_drop),
            y=train_df[y_var],
            eval_set=(test_df.drop(columns=cols_drop), test_df[y_var]),
            cat_features=cat_features,
            early_stopping_rounds=100,
            verbose=0,
        )

        # Get the validation RMSE
        val_pred = model_pip.predict(test_df.drop(columns=cols_drop))
        val_rmse = np.sqrt(mean_squared_error(test_df[y_var], val_pred))

        return val_rmse

    # Initialize the study
    study = optuna.create_study(direction="minimize")

    # Optimize the study
    study.optimize(objective, n_trials=10000)

    # Get the best parameters
    print(f"Best parameters found: {study.best_params}")
    # Best parameters found: {'iterations': 963, 'depth': 3, 'learning_rate': 0.24202759640169777, 'random_strength': 10, 'bagging_temperature': 0.47684028154195857, 'border_count': 196}
    print(f"Best validation RMSE: {study.best_value}")


def cb_tunning33():
    from sklearn.model_selection import RandomizedSearchCV, GroupKFold
    from scipy.stats import uniform, randint

    show_plot, check_var, save_imp_feat = True, False, False
    feat_to_train_df = features_agg_df.copy()
    y_var = "yield_gap"
    num_features = ["rm", "iacornsr"]
    cat_features = ["product_brand", "rm_zone"]
    num_feat_to_use = None
    y_vars = list(set([y_var, "yield_kg_ha"]))
    cols_drop = ["year", "id_loc", "id_trial"] + y_vars

    params_dict = {
        "loss_function": "RMSE",
    }

    model_pip = cb.CatBoostRegressor(
        cat_features=cat_features,
        logging_level="Silent",
        allow_writing_files=False,
        **params_dict,
    )
    preprocessed_df = preprocessing_cb(
        feat_to_train_df,
        y_var=y_var,
        num_features=num_features,
        cat_features=cat_features,
        check_var=check_var,
        num_feat_to_use=num_feat_to_use,
        sub_dir=sub_dir,
    )

    # Define the parameter distribution
    param_dist = {
        "depth": randint(2, 10),
        "learning_rate": uniform(0.01, 0.3),
        "iterations": randint(10, 1000),
        "l2_leaf_reg": [1, 3, 5, 7, 9],
    }

    # # Initialize the CatBoost model
    # model = CatBoostRegressor(logging_level='Silent')

    # # Create a pipeline (if you have preprocessing steps)
    # model_pip = make_pipeline(preprocessing_dummies, model)

    # Define the GroupKFold cross-validator
    # from sklearn.model_selection import GroupKFold
    group_kfold = GroupKFold(n_splits=4)

    # Define the groups (the column used for grouping)
    groups = preprocessed_df["year"]

    # Initialize RandomizedSearchCV
    random_search = RandomizedSearchCV(
        estimator=model_pip,
        param_distributions=param_dist,
        n_iter=200,  # Number of parameter settings sampled
        scoring="neg_mean_squared_error",
        cv=group_kfold,  # Use GroupKFold for cross-validation
        verbose=1,
        random_state=42,
        n_jobs=-1,  # Use all available cores
    )

    # Fit RandomizedSearchCV
    random_search.fit(
        X=preprocessed_df.drop(columns=cols_drop),
        y=preprocessed_df[y_var],
        groups=groups,  # Pass the groups to the fit method
    )

    # Get the best parameters
    print(f"Best parameters found: {random_search.best_params_}")
    print(f"Best CV RMSE: {-random_search.best_score_}")
    cv_results_df = pd.DataFrame(random_search.cv_results_)
    ggplot(cv_results_df) + geom_point(
        aes(x="param_learning_rate", y="mean_test_score")
    )
    ggplot(cv_results_df) + geom_point(aes(x="param_depth", y="mean_test_score"))
    ggplot(cv_results_df) + geom_point(aes(x="param_iterations", y="mean_test_score"))
    ggplot(cv_results_df) + geom_point(aes(x="param_l2_leaf_reg", y="mean_test_score"))


# --------------------------------------------------------------
# Finlay
# --------------------------------------------------------------
def filter_finlay_rec(features_agg_df, regressions_df, x_var, y_var, ranking_scn_df):
    """
    Do it manually, to have more control and be able to set limits
    """
    # Add Potential yield
    # features_agg_df["yield_potential"] = features_agg_df.groupby(["id_trial", "year"])["yield_kg_ha"].transform("max")

    # Merge Features with Regression Coefficients
    preds_agg_df = pd.merge(features_agg_df, regressions_df)

    # --------------------------------------------------------------------
    # Quality Control
    # --------------------------------------------------------------------
    # preds_agg_df=preds_agg_df.loc[(preds_agg_df["train_year_cnt"]>1)]
    # preds_agg_df["ei_kg_ha"] = preds_agg_df["ei_kg_ha"].clip(lower=preds_agg_df["train_ei_min"], upper=preds_agg_df["train_ei_max"])

    # Filter Top Products by RM ranking using LOYO approach ---------
    preds_agg_df = pd.merge(
        preds_agg_df,
        ranking_scn_df[["scenario", "product_brand", "year", "yield_pred"]],
    )

    # Rename yield so we can export different y_vars in the same columns
    preds_agg_df["yield_obs"] = preds_agg_df[y_var].copy()
    if y_var != "yield_kg_ha":
        preds_agg_df.drop(y_var, axis=1, inplace=True)

    # --------------------------------------------------------------------
    # Yield Predictions
    preds_agg_df["yield_pred"] = (
        preds_agg_df[x_var] * preds_agg_df["coefficient"] + preds_agg_df["intercept"]
    )
    # Get the chosen product for each loc_id -----------------------------

    # print(benchmark_rec_df["yield_model"].mean())
    # print(model_rec_df["yield_model"].mean())
    # model_rec_df.groupby("rm_zone")["rm"].mean()

    return preds_agg_df

    # ANALYSIS ----------------------------------------------------------
    def finlay_analize_errors():
        # Add yield loss w/ benchmark
        benchmark_tmp = benchmark_rec_df[
            ["id_trial", "yield_model", "product_brand"]
        ].rename({"product_brand": "product_bench"}, axis=1)
        model_rec_df = pd.merge(model_rec_df, benchmark_tmp, how="left", on="id_trial")
        # model_rec_df["yield_potential_diff"] = model_rec_df["yield_model"] - model_rec_df["yield_potential"]
        model_rec_df["yield_model_diff"] = (
            model_rec_df["yield_model"] - model_rec_df["yield_model"]
        )

        model_rec_df["yield_model_diff"].describe()

        model_rec_df.sort_values("yield_model_diff").head(10)
        model_rec_df.groupby(["year", "rm_zone"]).agg(
            yield_model_diff=("yield_model_diff", "mean")
        )

        (
            ggplot(model_rec_df, aes(x="train_rsquared", y="yield_model_diff"))
            + geom_point()
            + geom_smooth(method="lm", se=False)
        )
        (
            ggplot(model_rec_df, aes(x="train_rmse", y="yield_model_diff"))
            + geom_point()
            + geom_smooth(method="lm", se=False)
        )
        (
            ggplot(model_rec_df, aes(x="yield_potential_diff", y="yield_model_diff"))
            + geom_point()
            + geom_smooth(method="lm", se=False)
        )

        # Yield Pred seems to correlate well
        (
            ggplot(model_rec_df, aes(x="yield_pred", y="yield_model_diff"))
            + geom_point()
            + geom_smooth(method="lm", se=False)
        )
        (
            ggplot(model_rec_df, aes(x="train_ei_min", y="yield_model_diff"))
            + geom_point()
            + geom_smooth(method="lm", se=False)
        )

        model_rec_df.groupby("product_brand")["yield_model_diff"].sum().sort_values()

    # ----------------------------------------------------------
    # Check GRAPH
    # ----------------------------------------------------------
    def check_prediction_graph_finlay():
        # year, loc, products = 2022, "Clarence_22", ["c7366", "64b5"]

        model_rec_tmp = (
            model_rec_df.sort_values("yield_model_diff")
            .head(10)
            .reset_index(drop=False)
        )
        year, loc, hyb1, hyb2 = model_rec_tmp.loc[
            3, ["year", "id_trial", "product_brand", "product_bench"]
        ]
        products = [hyb1, hyb2]
        print(f"Year: {year}, Trial: {loc}")

        reg_tmp = (
            preds_df.loc[
                (preds_df["year"] == year) & (preds_df["product_brand"].isin(products)),
                [
                    "product_brand",
                    "train_ei_min",
                    "train_ei_max",
                    "coefficient",
                    "intercept",
                ],
            ]
            .drop_duplicates()
            .reset_index(drop=True)
        )
        train_tmp = features_agg_df.loc[
            (features_agg_df["year"] != year)
            & (features_agg_df["product_brand"].isin(reg_tmp["product_brand"].unique()))
        ]
        test_tmp = features_agg_df.loc[
            (features_agg_df["year"] == year)
            & (features_agg_df["product_brand"].isin(reg_tmp["product_brand"].unique()))
        ]

        # Expand to more EI
        lim_min, lim_max = train_tmp["ei_kg_ha"].min(), train_tmp["ei_kg_ha"].max()
        reg_tmp["key"] = 0
        df2 = pd.DataFrame({"ei_kg_ha": [lim_min, lim_max]})
        df2["key"] = 0
        reg_tmp = pd.merge(reg_tmp, df2, on="key").drop("key", axis=1)
        reg_tmp["yield_pred"] = (
            reg_tmp[x_var] * reg_tmp["coefficient"] + reg_tmp["intercept"]
        )

        ei_test = test_tmp.loc[test_tmp["id_trial"] == loc, "ei_kg_ha"].mean()
        g = (
            ggplot()
            + geom_point(
                train_tmp,
                aes(x="ei_kg_ha", y="yield_kg_ha", color="product_brand"),
                size=0.001,
            )
            + geom_line(
                reg_tmp, aes(x="ei_kg_ha", y="yield_pred", color="product_brand")
            )
            # +geom_smooth(method="lm", se=False, size=0.8, linetype="dashed")
            + geom_vline(xintercept=ei_test)
            + labs(
                title="Yield vs Environmental Index (EI) by Product",
                x="EI (kg/ha)",
                y="Yield (kg/ha)",
            )
            + theme_ff()
            + theme(
                # legend_position='none',
                figure_size=(5, 4),
            )
        )
        display(g)

        g = (
            ggplot()
            + geom_point(
                test_tmp,
                aes(x="ei_kg_ha", y="yield_kg_ha", color="product_brand"),
                size=1,
            )
            + geom_line(
                reg_tmp, aes(x="ei_kg_ha", y="yield_pred", color="product_brand")
            )
            + geom_vline(xintercept=ei_test)
            + labs(
                title="Yield vs Environmental Index (EI) by Product",
                x="EI (kg/ha)",
                y="Yield (kg/ha)",
            )
            + theme_ff()
            + theme(
                # legend_position='none',
                figure_size=(5, 4),
            )
        )
        display(g)


if False:
    feat_to_train_df, aggregate_train_set, show_plot = (
        features_agg_df,
        None,
        False,
    )


def get_recommendations_finlay(
    methods_sum_df,
    benchmark_rec_df,
    feat_to_train_df,
    features_agg_df,
    ranking_scn_df,
    crop,
    sub_dir,
    aggregate_train_set=False,
    show_plot=False,
):
    y_var, x_var = "yield_kg_ha", "ei_kg_ha"

    if show_plot:
        g = (
            ggplot(
                features_agg_df.loc[
                    (features_agg_df["seen"] == 1)
                    & (features_agg_df["scn_selected"] == 1)
                ],
                aes(x="ei_kg_ha", y="yield_kg_ha", color="product_brand"),
            )
            + geom_point(size=0.001)
            + geom_smooth(method="lm", se=False, size=0.8)
            + labs(
                title="Yield vs Environmental Index (EI) by Product",
                x="EI (kg/ha)",
                y="Yield (kg/ha)",
            )
            + theme_ff()
            + theme(
                legend_position="none",
                figure_size=(5, 4),
            )
        )
        display(g)
        g.save(
            f"/depot/ciampitti/data/mandrini/seed_rec_article/figures/{crop}/{sub_dir}/finlay_reggressions_{irrigate}.png",
            dpi=300,
        )
    # ---------------------------------------------------------------------------
    y_vars = list(set(["yield_obs", "yield_kg_ha"]))
    cols_keep_preds = [
        "set",
        "id_loc",
        "id_trial",
        "iteration",
        "year",
        "product_brand",
        "yield_pred",
        "train_size",
    ] + y_vars
    preds_ls = list()
    cols_grp1 = ["year", "product_brand"]

    preprocessed_df = feat_to_train_df.copy()

    # Rename yield so we can export different y_vars in the same columns
    preprocessed_df["yield_obs"] = preprocessed_df[y_var].copy()
    if y_var != "yield_kg_ha":
        preprocessed_df.drop(y_var, axis=1, inplace=True)
    # Reset index of the preprocessed dataframe
    preprocessed_df.reset_index(drop=True, inplace=True)

    iteration_count = 0
    regressions_ls = list()
    for group_keys, test_df in preprocessed_df.groupby(cols_grp1):
        iteration_count += 1
        # print(f"Year: {year}, Product: {hyb}")
        year, hyb = group_keys
        train_df = preprocessed_df[
            (preprocessed_df["year"] != year)
            & (preprocessed_df["product_brand"] == hyb)
        ].copy()
        seen_combinations = get_seen_combinations(train_df, crop)
        test_df = pd.merge(test_df, seen_combinations, how="inner")

        # Save for later. It gets lost during aggregations
        train_year_cnt = len(train_df["year"].unique())
        train_trial_cnt = (len(train_df["id_trial"].unique()),)

        if (len(train_df["id_trial"].unique()) < 2) | (len(test_df) == 0):
            continue

        if aggregate_train_set in ["reps", "features"]:
            cols_value = list(set(["yield_obs", "yield_kg_ha"]))

            # Always aggregate the reps first:
            cols_grp2 = ["id_loc", "id_trial", "year", "product_brand", x_var]
            train_df = train_df.groupby(cols_grp2)[cols_value].mean().reset_index()

            # If necessary aggregate again by features
            if aggregate_train_set == "features":
                cols_grp3 = ["product_brand", x_var]  # average same features
                train_df = train_df.groupby(cols_grp3)[cols_value].mean().reset_index()

        model_pip = LinearRegression()
        model_pip.fit(train_df[[x_var]], train_df["yield_obs"])

        # Make predictions for training year -----------------------------
        train_df["yield_pred"] = model_pip.predict(train_df[[x_var]])

        # Make predictions for testing year ------------------------------
        test_df["yield_pred"] = model_pip.predict(test_df[[x_var]])

        # -----------------------------------------------------------------
        reg_tmp = pd.DataFrame(
            {
                "year": year,
                "product_brand": hyb,
                "train_ei_min": train_df["ei_kg_ha"].min(),
                "train_ei_max": train_df["ei_kg_ha"].max(),
                "train_year_cnt": train_year_cnt,
                "train_trial_cnt": train_trial_cnt,
                "train_obs_cnt": len(train_df),
                "test_trial_cnt": len(test_df["id_trial"].unique()),
                "test_obs_cnt": len(test_df),
                "coefficient": model_pip.coef_,
                "intercept": model_pip.intercept_,
                "train_rmse": root_mean_squared_error(
                    train_df["yield_obs"], train_df["yield_pred"]
                ),
                "test_rmse": root_mean_squared_error(
                    test_df["yield_obs"], test_df["yield_pred"]
                ),
                "train_rsquared": r2_score(
                    train_df["yield_obs"], train_df["yield_pred"]
                ),
                "test_rsquared": r2_score(test_df["yield_obs"], test_df["yield_pred"]),
            }
        )
        regressions_ls.append(reg_tmp)
        # ---------------------------------------------------------------------------
        # Plot Line on Training
        line_fit = train_df[["ei_kg_ha", "yield_pred"]].drop_duplicates()
        (
            ggplot(train_df, aes(x="ei_kg_ha", y="yield_kg_ha"))
            + geom_point(color=DAG_YELLOW)
            + geom_line(line_fit, aes(x="ei_kg_ha", y="yield_pred"), color=DAG_GREEN)
            + labs(title="Training")
            + theme_ff()
        )
        # And Testing
        line_fit = test_df[["ei_kg_ha", "yield_pred"]].drop_duplicates()
        (
            ggplot()
            + geom_point(test_df, aes(x="ei_kg_ha", y="yield_kg_ha"), color=DAG_YELLOW)
            + geom_line(line_fit, aes(x="ei_kg_ha", y="yield_pred"), color=DAG_GREEN)
            + labs(title="Testing")
            + theme_ff()
        )

    # ---------------------------------------------------------------------------
    # Merge all predictions ---------------------------------------------
    regressions_df = pd.concat(regressions_ls, ignore_index=True)

    # Get recs manually to make some quality checks
    preds_agg_df = filter_finlay_rec(
        features_agg_df, regressions_df, x_var, y_var, ranking_scn_df
    )
    preds_agg_df = filter_preds(preds_agg_df)

    model_rec_df = (
        preds_agg_df.sort_values("yield_pred", ascending=False)
        .groupby(["id_trial", "year"])
        .head(1)
        .rename({"yield_kg_ha": "yield_model"}, axis=1)
        .drop("yield_pred", axis=1)
        .reset_index(drop=True)
    )

    model_rec_paired_df, metrics_sum_df = get_metrics_run(
        benchmark_rec_df, model_rec_df, preds_agg_df, by_year=False
    )

    metrics_sum_df[["method", "group", "choice"]] = (
        "finlay",
        y_var,
        str(aggregate_train_set),
    )

    methods_sum_df = add_to_methods_table(metrics_sum_df, methods_sum_df)
    # Also get metrics by year
    model_rec_paired_df, metrics_year_df = get_metrics_run(
        benchmark_rec_df, model_rec_df, preds_agg_df, by_year=True
    )

    return methods_sum_df, metrics_year_df


def get_mean_preds(features_agg_df, y_var_ls, cols_export):
    cat_features = ["product_brand", "rm_zone"]
    year = 2020
    y_var = "yield_loss"
    preds_mean_ls = list()
    cols_set = [
        "set",
        "year",
        "args_str",
    ]
    for y_var in y_var_ls:
        cat_features_str = concatenate_elements([cat_features])
        args_str = f"mean/{cat_features_str[0]}/{y_var}/na/na"
        preprocessed_df = features_agg_df.copy()
        # Rename yield so we can export different y_vars in the same columns
        preprocessed_df["yield_obs"] = preprocessed_df[y_var].copy()
        if y_var != "yield_kg_ha":
            preprocessed_df.drop(y_var, axis=1, inplace=True)
        for year in preprocessed_df["year"].unique():
            train_df = preprocessed_df[features_agg_df["year"] != year].copy()
            test_df = preprocessed_df[features_agg_df["year"] == year].copy()
            # Keep only seen combinations, to match benchmark
            # seen_combinations = train_df[
            #     ["rm_zone", "product_brand"]
            # ].drop_duplicates()
            seen_combinations = get_seen_combinations(train_df, crop)
            test_df = pd.merge(test_df, seen_combinations, how="inner")

            means_df = (
                train_df.groupby(cat_features)["yield_obs"]
                .mean()
                .reset_index()
                .rename({"yield_obs": "yield_pred"}, axis=1)
            )
            train_df = pd.merge(train_df, means_df, on=cat_features, how="left")
            train_df[cols_set] = ("train", year, args_str)
            preds_mean_ls.append(train_df[train_df.columns.intersection(cols_export)])

            test_df = pd.merge(test_df, means_df, on=cat_features, how="left")
            test_df[cols_set] = ("test", year, args_str)
            preds_mean_ls.append(test_df[test_df.columns.intersection(cols_export)])

    preds_mean_df = pd.concat(preds_mean_ls, ignore_index=True)

    # Get the chosen product for each loc_id -----------------------------
    # Aggregate yield for different reps
    cols_grp = [i for i in preds_mean_df.columns if "yield_" not in i]
    preds_agg_mean_df = (
        preds_mean_df.loc[preds_mean_df["set"] == "test"]
        .groupby(cols_grp)[["yield_pred", "yield_obs", "yield_kg_ha"]]
        .mean()
        .reset_index()
    )

    # Choose best product
    cols_grp2 = [i for i in cols_grp if i not in ["product_brand", "set"]]
    model_rec_mean_df = (
        preds_agg_mean_df.sort_values("yield_pred", ascending=False)
        .groupby(cols_grp2)
        .head(1)
        .rename({"yield_kg_ha": "yield_model"}, axis=1)
        .reset_index(drop=True)
    )
    return preds_agg_mean_df, model_rec_mean_df


def limit_depth(cb_depth, trees_cnt):
    if (cb_depth is not None) and (trees_cnt is not None):
        cb_depth_plateau = 6
        trees_cnt_plateau = 10
        if trees_cnt > 10000:
            cb_depth = min(cb_depth, cb_depth_plateau)
        else:
            slope = (14 - cb_depth_plateau) / (trees_cnt_plateau)
            cb_depth_max = int(14 - slope * int(trees_cnt / 1000))
            cb_depth = min(cb_depth, cb_depth_max)
    return cb_depth


def process_combination(combination):
    # Unpack arguments
    (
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
        cat_pipeline,
    ) = combination

    # Skip to avoid kernel crash
    if (trees_cnt is not None and cb_depth is not None) and (
        trees_cnt >= 10000 and cb_depth >= 8
    ):
        return

    # Priorize cat_features: if a feat in num_features is in cat_features it goes as categorical
    num_features = [i for i in num_features if i not in cat_features]
    # cb_depth = limit_depth(cb_depth, trees_cnt)
    # Prepare Features------------------------------------------------
    # Concatenate all arguments
    num_features_str, cat_features_str = concatenate_elements(
        [num_features, cat_features],
        separator="-",
    )

    args_str = concatenate_elements(
        [
            [
                model_str,
                num_features_str,
                cat_features_str,
                y_var,
                loss_func,
                str(cb_depth),
                str(trees_cnt),
            ]
        ],
        separator="+",
    )[0]

    print(args_str)
    file_path1 = f"{dir_path}/preds/{args_str}.parquet"
    file_path2 = f"{dir_path}/model_rec/{args_str}.parquet"
    file_path3 = f"{dir_path}/rmse_set_year/{args_str}.parquet"
    file_path4 = f"{dir_path}/rmse_set/{args_str}.parquet"
    file_path5 = f"{dir_path}/metrics/{args_str}.parquet"

    check_and_make_directory(file_path1)
    check_and_make_directory(file_path2)
    check_and_make_directory(file_path3)
    check_and_make_directory(file_path4)
    check_and_make_directory(file_path5)
    if os.path.isfile(file_path1):
        print("Already Processed")
        return

    # Prepare Model------------------------------------------------
    if sklearn_mod:
        model = RandomForestRegressor(
            random_state=42, criterion=loss_func
        )  # n_estimators=100,

        preprocessing_pip = ColumnTransformer(
            [
                ("num", num_pipeline_median, num_features),
                ("cat", cat_pipeline, cat_features),
            ],
        )
        model_pip = make_pipeline(preprocessing_pip, model)

    elif loss_func in ["YetiRank", "QueryRMSE"]:

        model_pip = cb.CatBoostRanker(
            cat_features=cat_features,
            loss_function=loss_func,
            logging_level="Silent",
            allow_writing_files=False,
            random_seed=42,
            depth=cb_depth,
            iterations=trees_cnt,
            # depth=2,
            # iterations=100,
        )

    else:
        model_pip = cb.CatBoostRegressor(
            cat_features=cat_features,
            loss_function=loss_func,
            logging_level="Silent",
            allow_writing_files=False,
            random_seed=42,
            depth=cb_depth,
            iterations=trees_cnt,
            # depth=2,
            # iterations=100,
        )

    preprocessed_df = features_agg_df.copy()

    # Rename yield so we can export different y_vars in the same columns
    # preprocessed_df["yield_obs"] = preprocessed_df[y_var].copy()
    # if y_var != "yield_kg_ha":
    #     preprocessed_df.drop(y_var, axis=1, inplace=True)

    args_dict = {
        "model_pip": model_pip,
        "preprocessed_df": preprocessed_df,
        "features_agg_df": features_agg_df,
        "y_var": y_var,
        "cat_features": cat_features,
        "num_features": num_features,
        "show_plot": show_plot,
        "sub_dir": sub_dir,
    }

    preds_agg_tmp, model_rec_tmp, rmse_set_year_tmp, rmse_set_tmp = (
        get_recommendations_cv(**args_dict)
    )

    metrics_tmp = process_metrics_file(preds_df=preds_agg_tmp, args_str=args_str)

    # preds_feat_df = preds_tmp.loc[preds_tmp["set"]=="test"].copy()
    # preds_none_df = preds_tmp.loc[preds_tmp["set"]=="test"].copy()

    preds_agg_tmp["args_str"] = args_str
    model_rec_tmp["args_str"] = args_str
    rmse_set_year_tmp["args_str"] = args_str
    rmse_set_tmp["args_str"] = args_str
    metrics_tmp["args_str"] = args_str

    # Filter only test set to reduce load
    # preds_tmp = preds_tmp.loc[preds_tmp["set"] == "test"]

    preds_agg_tmp.to_parquet(file_path1)
    model_rec_tmp.to_parquet(file_path2)
    rmse_set_year_tmp.to_parquet(file_path3)
    rmse_set_tmp.to_parquet(file_path4)
    metrics_tmp.to_parquet(file_path5)


def load_loop_file(f, file_type, test_only):
    d = pd.read_parquet(f)
    if test_only:
        d = d.loc[d["set"] == "test"]

    if file_type == "preds":
        d.rename(
            {
                "yield_gap": "yield_obs",
                "yield_rel": "yield_obs",
                "yield_loss": "yield_obs",
            },
            axis=1,
            inplace=True,
        )
        if "yield_obs" not in d.columns:
            d["yield_obs"] = d["yield_kg_ha"]
    return d


# file_type, test_only, chosen_runs="model_rec", False, None
def load_test_loop_files(
    dir_path, file_type="preds", test_only=True, chosen_runs=None, model_str=None
):
    allowed_file_types = ["preds", "model_rec", "rmse_set_year", "rmse_set", "metrics"]

    if file_type not in allowed_file_types:
        print(
            f"Invalid file_type '{file_type}'. Possible options are: {allowed_file_types}"
        )
        return None

    # Model rec doesn't have the set columns. We need to force test_only to False
    if file_type in ["model_rec"]:
        test_only = False

    if model_str is not None:
        f_list = glob.glob(f"{dir_path}/{file_type}/{model_str}+*.parquet")
    else:
        f_list = glob.glob(f"{dir_path}/{file_type}/*.parquet")

    # Filter the file list based on chosen_runs
    if chosen_runs is not None:
        chosen_basenames = set(chosen_runs)
        f_list = [
            f
            for f in f_list
            if os.path.splitext(os.path.basename(f))[0] in chosen_basenames
        ]

    # f = f_list[0]
    df = pd.concat(
        [load_loop_file(f, file_type, test_only) for f in f_list], ignore_index=True
    )
    # DELETE in the future
    df["args_str"] = df["args_str"].str.replace("|", "+")

    if today_date != "20250730":
        assert (
            len(df.groupby("args_str").size().unique()) == 1
        ), "Preds have unequal count per run"

    return df


def spearman_corr_grp(group):
    if len(group["yield_pred"].unique()) == 1:
        # If there is no variation, return zero
        corr_out = 0
    else:
        corr_out = spearmanr(group["yield_pred"], group["yield_obs"])[0]
    return corr_out


def get_top_5_grp(group):
    top_yield_obs = group.nlargest(5, "yield_obs").index
    top_yield_pred = group.nlargest(5, "yield_pred").index
    top_5_score = len(top_yield_pred[top_yield_pred.isin(top_yield_obs)])
    return top_5_score


def get_top_10_grp(group):
    top_yield_obs = group.nlargest(10, "yield_obs").index
    top_yield_pred = group.nlargest(10, "yield_pred").index
    top_10_score = len(top_yield_pred[top_yield_pred.isin(top_yield_obs)])
    return top_10_score


# preds_df = preds_agg_tmp.copy()


def process_metrics_file(
    f=None, file_type=None, preds_df=None, args_str=None, test_only=False
):
    if preds_df is None:
        args_str = os.path.splitext(os.path.basename(f))[0]
        print(args_str)
        preds_df = load_loop_file(f, file_type, test_only)

    # Get the avg yield obs and pred for each iteration and set and product_brand
    preds_sum = (
        preds_df.groupby(["iteration", "product_brand", "set"])
        .agg(
            yield_obs=("yield_obs", "median"),
            # yield_obs=("yield_obs", "mean"),
            yield_pred=("yield_pred", "median"),
            # yield_pred=("yield_pred", "mean"),
            trial_cnt=("id_trial", "nunique"),
        )
        .reset_index()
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
    preds_sum_wide = preds_sum_wide.loc[
        ~preds_sum_wide["yield_pred_test"].isna()
    ].copy()

    # pred_dev: the difference between the mean predicted yield in the test set and the mean observed yield in the training set
    preds_sum_wide["pred_dev"] = (
        preds_sum_wide["yield_pred_test"] - preds_sum_wide["yield_obs_train"]
    )
    # obs_dev: the difference between the mean observed yield in the test set and the mean observed yield in the trainining set
    preds_sum_wide["obs_dev"] = (
        preds_sum_wide["yield_obs_test"] - preds_sum_wide["yield_obs_train"]
    )

    # The model is limited by the training set, but can do slight adjustments
    # we want the model to make those slight adjistments in the right direction.
    corr_val_mean, _ = pearsonr(
        preds_sum_wide["yield_obs_test"], preds_sum_wide["yield_pred_test"]
    )  # this is what the benchmark does
    corr_val_dev, _ = pearsonr(
        preds_sum_wide["obs_dev"], preds_sum_wide["pred_dev"]
    )  # This is what a model should do to beat the benchmark

    # plot_obs_vs_pred(preds_sum_wide, x_var="obs_dev", y_var="pred_dev")

    # g = (
    #     ggplot(preds_sum_wide, aes(x="yield_obs_test", y="yield_pred_test"))
    #     + geom_point(color=DAG_YELLOW, size=0.05)
    #     + geom_smooth(color=DAG_GREEN, method="lm", se=False)
    #     + labs(
    #         x="Obs. Yield Dev (Obs. Test - Obs. Mean Train)",
    #         y="Pred. Yield Dev (Pred. Test - Obs. Mean Train)",
    #         title="Relative Yield Deviations",
    #     )
    #     + theme_ff()
    #     + theme(
    #         figure_size=[6, 3],
    #         # plot_title=element_text(margin={"b": 20}),  # Increase the bottom margin
    #         # axis_text_x=element_text(angle=45),
    #     )
    # )
    # display(g)
    # ----------------------------------------------------------------------------
    # Calculate ranking correlation

    test_df = preds_df.loc[(preds_df["set"] == "test")]

    corr_rank_all, _ = spearmanr(test_df["yield_pred"], test_df["yield_obs"])

    # group_ls = list(test_df.groupby("id_trial"))
    # group=group_ls[10][1]

    ranking_metrics_df = (
        test_df.groupby("id_trial")
        .apply(
            lambda group: pd.Series(
                {
                    "corr_rank": spearman_corr_grp(group),
                    "top_5_score": get_top_5_grp(group),
                    "top_10_score": get_top_10_grp(group),
                    "n": len(group),
                }
            ),
            include_groups=False,
        )
        .reset_index()
        .sort_values("n", ascending=True)
    )

    corr_rank_grp = ranking_metrics_df["corr_rank"].mean()
    top_5_score = ranking_metrics_df.loc[
        ranking_metrics_df["n"] >= 10, "top_5_score"
    ].mean()
    top_10_score = ranking_metrics_df.loc[
        ranking_metrics_df["n"] >= 15, "top_10_score"
    ].mean()
    # ----------------------------------------------------------------------------
    # Check variability in predictions (does the same product get different predictions in different locs?)
    variability_df = (
        test_df.groupby(["set", "iteration", "product_brand"])
        .agg(
            yield_pred_min=("yield_pred", "min"),
            yield_pred_max=("yield_pred", "max"),
            yield_pred_std=("yield_pred", "std"),
        )
        .sort_values("yield_pred_std", ascending=True)
        .reset_index()
    )

    variability_df["yield_pred_std"] = variability_df["yield_pred_std"].fillna(0)
    variability_sum = (
        variability_df.groupby("set")["yield_pred_std"].mean().reset_index()
    )
    yield_pred_std = variability_sum["yield_pred_std"].values[0]

    # ----------------------------------------------------------------------------
    metrics_tmp = pd.DataFrame(
        {
            "args_str": [args_str],
            "corr_val_dev": [round(corr_val_dev, 3)],
            "corr_val_mean": [round(corr_val_mean, 3)],
            "corr_rank_grp": [round(corr_rank_grp, 3)],
            "corr_rank_all": [round(corr_rank_all, 3)],
            "top_5_score": [round(top_5_score, 3)],
            "top_10_score": [round(top_10_score, 3)],
            "yield_pred_std": [round(yield_pred_std, 3)],
        }
    )
    return metrics_tmp


def get_preds_metrics(dir_path, update=False, processes_use=3):
    f_out_path = f"{dir_path}/metrics.parquet"
    if (os.path.isfile(f_out_path)) and (not update):
        metrics_df = pd.read_parquet(f_out_path)
        return metrics_df
    test_only = False
    file_type = "preds"
    f_list = glob.glob(f"{dir_path}/{file_type}/*.parquet")
    # f_list = [f for f in f_list if "rf|" in f]

    # Create a partial function with file_type and test_only set
    process_metrics_file_partial = partial(
        process_metrics_file,
        preds_df=None,
        args_str=None,
        file_type=file_type,
        test_only=test_only,
    )
    if False:  # Testing
        # f = f_list[160]
        # process_metrics_file_partial(f)
        metrics_ls = list()
        for f in f_list[0:10]:
            print(f)
            metrics_ls.append(process_metrics_file_partial(f))
    # Start timing
    start_time = time.time()
    with multiprocessing.Pool(processes=processes_use) as pool:
        metrics_ls = pool.map(process_metrics_file_partial, f_list)
    # Calculate elapsed time
    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"Elapsed time: {elapsed_time:.2f} seconds")
    metrics_df = pd.concat(metrics_ls, ignore_index=True)
    metrics_df.sort_values("top_10_score", ascending=False, inplace=True)
    metrics_df.to_parquet(f_out_path)
    return metrics_df


if False:
    # Assign each key-value pair in args_dict to a local variable
    for key, value in args_test.items():
        locals()[key] = value


def plot_lowest_rmse_preds_vs_obs_fixed(rmse_set_df, dir_path, crop, irrigate, sub_dir):
    y_var = "yield_gap"
    graphs_ls = []
    for y_var in [
        "yield_rel",
        "yield_gap",
        # "yield_loss",
        "yield_kg_ha",
    ]:
        chosen_runs = (
            rmse_set_df.loc[
                (
                    rmse_set_df["y_var"] == y_var
                )  # & (rmse_set_df["depth"].astype(int) > 4)
            ]
            .head(1)
            .loc[:, "args_str"]
            .unique()
        )
        preds_lowest_rmse_df = load_test_loop_files(
            dir_path, file_type="preds", test_only=True, chosen_runs=chosen_runs
        )
        # if y_var == "yield_loss":
        #     # Re-scale yield_loss
        #     preds_lowest_rmse_df["yield_pred"] = reescale_to_max(
        #         preds_lowest_rmse_df, var="yield_pred"
        #     )
        #     preds_lowest_rmse_df["yield_obs"] = reescale_to_max(
        #         preds_lowest_rmse_df, var="yield_obs"
        #     )

        (g, corr_val, r2_val, rmse_val) = plot_obs_vs_pred(
            preds_lowest_rmse_df, x_var="yield_obs", y_var="yield_pred"
        )
        title_dict = {
            "yield_rel": "Relative Yield",
            "yield_gap": "Yield Gap (kg/ha)",
            "yield_loss": "Yield Loss (kg/ha)",
            "yield_kg_ha": "Yield (kg/ha)",
        }
        g = g + labs(
            x="Observed",
            y="Predicted",
            # color="",
            title=title_dict[y_var],
        )
        g
        graphs_ls.append(g)

    # Create a 2x2 grid for subplots
    fig, axs = plt.subplots(3, 1, figsize=(10, 12))

    # Iterate through plots and axes to add each plot to the corresponding subplot
    for plot, ax in zip(graphs_ls, axs.flatten()):
        # Save each plotnine plot to a bytes buffer
        buf = io.BytesIO()
        plot.save(buf, format="png")
        buf.seek(0)
        # Read the buffer as an image
        img = plt.imread(buf)
        ax.imshow(img)
        ax.axis("off")  # Turn off axis

    # Adjust layout
    plt.tight_layout()

    # Add a general title to the plot
    fig.suptitle(
        "Obs. vs. Preds. For Lowest RMSE Model",
        fontsize=10,
        fontproperties=roboto_font(),
    )

    # Adjust layout again to make room for the title
    plt.tight_layout(rect=[0, 0, 1, 0.99])

    # Save the final combined plot to a directory
    output_path = f"/depot/ciampitti/data/mandrini/seed_rec_article/figures/{crop}/{sub_dir}/plot_lowest_rmse_preds_vs_obs_fixed_{irrigate}.png"
    plt.savefig(output_path, dpi=300)
    plt.show()


def plot_lowest_rmse_preds_vs_obs_free(
    rmse_set_df, dir_path, crop, irrigate, sub_dir, cols_args
):
    chosen_runs = rmse_set_df.groupby("y_var").head(1).loc[:, "args_str"].unique()
    preds_lowest_rmse_df = load_test_loop_files(
        dir_path, file_type="preds", test_only=True, chosen_runs=chosen_runs
    )
    preds_lowest_rmse_df[cols_args] = preds_lowest_rmse_df["args_str"].str.split(
        "+", expand=True
    )

    g = (
        ggplot(preds_lowest_rmse_df, aes(x="yield_obs", y="yield_pred"))
        + geom_point(color=DAG_YELLOW, size=0.05)
        + geom_smooth(color=DAG_GREEN, method="lowess")
        + labs(
            x="Observed",
            y="Predicted",
            title="Obs. vs. Preds. For Lowest RMSE Model",
        )
        + theme_ff()
        + theme(
            dpi=300,
            figure_size=[6, 3],
            title=element_text(
                margin={"b": 10},
            ),
            plot_margin=0.01,
            panel_spacing=0.05,  # Increase the spacing between panels
            # strip_background=element_text(padding={'b': 10, 't': 10})  # Increase padding of the facet labels
            # axis_text_x=element_text(angle=45),
        )
        # + facet_grid(".~y_var", scales="free")
        + facet_wrap("~y_var", scales="free")
    )
    display(g)

    # Save the final combined plot to a directory
    g.save(
        f"/depot/ciampitti/data/mandrini/seed_rec_article/figures/{crop}/{sub_dir}/plot_lowest_rmse_preds_vs_obs_free_{irrigate}.png",
        dpi=300,
    )


def plot_metrics_vs_yield(metrics_df, crop, irrigate, sub_dir):
    graphs_ls = list()
    # --------------
    # RMSE

    g = (
        ggplot(
            metrics_df,
            aes(x="rmse", y="yield_model"),
        )
        + geom_point(aes(color="loss_func"), size=0.01)
        + geom_smooth(se=False, color=DAG_GREEN)
        + labs(
            x="RMSE",
            y="Rec. Mean Yield (kg/ha)",
            color="Loss Function",
            title="Recommendation Performance vs. RMSE",
        )
        + scale_color_manual(values=DAG_palette)
        + facet_grid(".~y_var", scales="free")
        + theme_ff()
        + guides(
            color=guide_legend(override_aes={"size": 3})
        )  # Adjust 'size' to increase the legend point size
        + theme(
            figure_size=[6, 3],
            plot_title=element_text(margin={"b": 20}),  # Increase the bottom margin
            axis_text_x=element_text(angle=45),
        )
    )
    graphs_ls.append(g)
    # --------------
    # corr_val_dev
    g = (
        ggplot(
            metrics_df,
            aes(x="corr_val_dev", y="yield_model"),
        )
        + geom_point(aes(color="loss_func"), size=0.01)
        + geom_smooth(se=False, color=DAG_GREEN)
        + labs(
            x="Correlation (obs_dev, pred_dev)",
            y="Rec. Mean Yield (kg/ha)",
            color="Loss Function",
            title="Recommendation Performance vs. Dev. Metric",
        )
        + scale_color_manual(values=DAG_palette)
        + facet_grid(".~y_var", scales="free")
        + theme_ff()
        + guides(
            color=guide_legend(override_aes={"size": 3})
        )  # Adjust 'size' to increase the legend point size
        + theme(
            figure_size=[6, 3],
            plot_title=element_text(margin={"b": 20}),  # Increase the bottom margin
            axis_text_x=element_text(angle=45),
        )
    )
    # display(g)
    # graphs_ls.append(g)

    # --------------
    # corr_rank_grp
    g = (
        ggplot(
            metrics_df,
            aes(x="yield_pred_std", y="yield_model"),
        )
        + geom_point(aes(color="loss_func"), size=0.01)
        + geom_smooth(se=False, color=DAG_GREEN)
        + labs(
            x="Yield Pred. Std. (kg/ha)",
            y="Rec. Mean Yield (kg/ha)",
            color="Loss Function",
            title="Recommendation Performance vs. Variability in Predictions",
        )
        + scale_color_manual(values=DAG_palette)
        + facet_grid(".~y_var", scales="free")
        + theme_ff()
        + guides(
            color=guide_legend(override_aes={"size": 3})
        )  # Adjust 'size' to increase the legend point size
        + theme(
            figure_size=[6, 3],
            plot_title=element_text(margin={"b": 20}),  # Increase the bottom margin
            axis_text_x=element_text(angle=45),
        )
    )

    # --------------
    # corr_rank_grp
    g = (
        ggplot(
            metrics_df,
            aes(x="corr_rank_grp", y="yield_model"),
        )
        + geom_point(aes(color="loss_func"), size=0.01)
        + geom_smooth(se=False, color=DAG_GREEN)
        + labs(
            x="Ranking Correlation",
            y="Rec. Mean Yield (kg/ha)",
            color="Loss Function",
            title="Recommendation Performance vs. Ranking Correlation",
        )
        + scale_color_manual(values=DAG_palette)
        + facet_grid(".~y_var", scales="free")
        + theme_ff()
        + guides(
            color=guide_legend(override_aes={"size": 3})
        )  # Adjust 'size' to increase the legend point size
        + theme(
            figure_size=[6, 3],
            plot_title=element_text(margin={"b": 20}),  # Increase the bottom margin
            axis_text_x=element_text(angle=45),
        )
    )
    graphs_ls.append(g)
    # --------------
    # Top 5 Score
    g = (
        ggplot(
            metrics_df,
            aes(x="top_5_score", y="yield_model"),
        )
        + geom_point(aes(color="loss_func"), size=0.01)
        + geom_smooth(se=False, color=DAG_GREEN)
        + labs(
            x="Top 5 Score",
            y="Rec. Mean Yield (kg/ha)",
            color="Loss Function",
            title="Recommendation Performance vs. Top 5 Score",
        )
        + scale_color_manual(values=DAG_palette)
        + facet_grid(".~y_var", scales="free")
        + theme_ff()
        + guides(
            color=guide_legend(override_aes={"size": 3})
        )  # Adjust 'size' to increase the legend point size
        + theme(
            figure_size=[6, 3],
            plot_title=element_text(margin={"b": 20}),  # Increase the bottom margin
            axis_text_x=element_text(angle=45),
        )
    )
    graphs_ls.append(g)

    # --------------
    # Create a 2x2 grid for subplots
    fig, axs = plt.subplots(3, 1, figsize=(10, 10))

    # Iterate through plots and axes to add each plot to the corresponding subplot
    for plot, ax in zip(graphs_ls, axs.flatten()):
        # Save each plotnine plot to a bytes buffer
        buf = io.BytesIO()
        plot.save(buf, format="png")
        buf.seek(0)
        # Read the buffer as an image
        img = plt.imread(buf)
        ax.imshow(img)
        ax.axis("off")  # Turn off axis

    # Adjust layout
    plt.tight_layout()

    # Add a general title to the plot
    fig.suptitle(
        "Metrics Analysis",
        fontsize=16,
        fontproperties=roboto_font(),
    )

    # Adjust layout again to make room for the title
    plt.tight_layout(rect=[0, 0, 1, 0.99])
    plt.show()

    # Save the final combined plot to a directory
    output_path = f"/depot/ciampitti/data/mandrini/seed_rec_article/figures/{crop}/{sub_dir}/plot_metrics_vs_yield_{irrigate}.png"
    plt.savefig(output_path, dpi=300)

    # Explore:

    (
        ggplot(
            metrics_df,
            aes(x="rmse", y="yield_model"),
        )
        + geom_point(aes(color="features", size="depth_num"))
        + geom_smooth(se=False, color=DAG_GREEN)
        # + labs(
        #     x="RMSE",
        #     y="Rec. Mean Yield (kg/ha)",
        #     color="Loss Function",
        #     title="Recommendation Performance vs. RMSE",
        # )
        # + scale_color_manual(values=DAG_palette)
        + facet_grid("loss_func~y_var", scales="free")
        + theme_ff()
        # + guides(
        #     color=guide_legend(override_aes={"size": 3})
        # )  # Adjust 'size' to increase the legend point size
        + theme(
            legend_position="none",
            figure_size=[6, 3],
            plot_title=element_text(margin={"b": 20}),  # Increase the bottom margin
            axis_text_x=element_text(angle=45),
        )
        # Limit size of points
        + scale_size(range=[0.01, 1])
    )
    # --------------


# model_rec_paired_df, preds_agg_df = model_rec_paired_df2.copy(), preds_df2.copy()
def get_product_summary(model_rec_paired_df, preds_agg_df):
    product_performance_df = (
        model_rec_paired_df.groupby("product_brand")
        .agg(
            yield_diff_mean=("yield_diff", "mean"),
            yield_diff_sum=("yield_diff", "sum"),
            win=("win", "sum"),
            tie=("tie", "sum"),
            loss=("loss", "sum"),
            rec_count=("yield_diff", "count"),
            train_size=("train_size", "mean"),
        )
        .astype(float)
        .round(2)
        .reset_index()
        .sort_values("yield_diff_sum", ascending=False)
    )

    # Filter preds for products that have more than certain amount of observation (if not rmse fails)
    preds_test_df = preds_agg_df.loc[preds_agg_df["set"] == "test"].copy()
    idx = preds_test_df.groupby(["product_brand"]).transform("size") >= 2
    preds_test_df = preds_test_df[idx].copy()

    # key, group =list(preds_test_df.groupby(["product_brand"]))[100]

    product_rmse_df = (
        preds_test_df.groupby(["product_brand"])
        .apply(
            lambda group: pd.Series(
                {
                    "rmse": root_mean_squared_error(
                        group["yield_obs"], group["yield_pred"]
                    ),
                    "corr": pearsonr(group["yield_obs"], group["yield_pred"])[0],
                    "test_cnt": len(group),
                }
            ),
            include_groups=False,
        )
        .reset_index()
        .sort_values("rmse")
    )
    # Merge the rmse with the performance by product and check if there is any pattern
    product_performance_df2 = pd.merge(
        product_performance_df, product_rmse_df, on="product_brand", how="left"
    )
    return product_performance_df2


def product_performance_to_gsheet(
    product_performance_df, gsheet_obj, sheet_id, sub_dir
):
    if sub_dir == "icpt":
        range_id = "icpt_product_perf!O1"  # Tab
        clear_range_id = f"{range_id}:Z100"
    else:
        range_id = "sc_product_perf!N3"  # Tab
        clear_range_id = f"{range_id}:Z100"

    response = pd_to_gsheets(
        product_performance_df,
        gsheet_obj,
        sheet_id,
        range_id,
        clear_sheet=True,
        clear_range_id=clear_range_id,
        chunk_size=3000,
        verbose=True,
    )


if False:
    # y_var = "yield_loss"
    # cat_features = ["product_brand"]
    # features = ["rm", "rm_zone", "iacornsr"]
    # feat_to_train_df = features_df.copy()
    # aggregate_train_set = "features"
    params_dict = {"loss_function": "MAE"}  # , "iterations": 100, "depth": 6
    y_var = "yield_loss"
    cat_features = ["product_brand", "rm_zone"]
    num_features = ["rm", "lat", "lon", "aws0_150", "nccpi3corn"]
    feat_to_train_df = features_agg_df
    aggregate_train_set = None

    (
        num_feat_to_use,
        show_plot,
        check_var,
        early_stop,
    ) = (None, False, False, True)
    method_group_choice = ["catboost", "-", "static"]

    pred_with_cb(
        methods_sum_df,
        benchmark_rec_df,
        y_var=y_var,
        cat_features=cat_features,
        num_features=num_features,
        features_agg_df=features_agg_df,
        feat_to_train_df=feat_to_train_df,
        aggregate_train_set=aggregate_train_set,
        method_group_choice=method_group_choice,
        params_dict=params_dict,
        num_feat_to_use=None,
        show_plot=show_plot,
        sub_dir=sub_dir,
        early_stop=early_stop,
    )


def pred_with_cb(
    methods_sum_df,
    benchmark_rec_df,
    y_var="yield_kg_ha",
    num_features="all_num",
    cat_features=["product_brand"],
    params_dict={"loss_function": "RMSE"},
    features_agg_df=None,
    feat_to_train_df=None,
    aggregate_train_set=False,
    method_group_choice=None,
    num_feat_to_use=None,
    show_plot=True,
    sub_dir=None,
    early_stop=False,
):
    model_pip = cb.CatBoostRegressor(
        cat_features=cat_features,
        logging_level="Silent",
        allow_writing_files=False,
        random_seed=42,
        **params_dict,
    )
    # model_pip.get_params()
    preprocessed_df = feat_to_train_df.copy()
    preprocessed_df[cat_features] = preprocessed_df[cat_features].astype(str)

    args_dict = {
        "model_pip": model_pip,
        "preprocessed_df": preprocessed_df,
        "features_agg_df": features_agg_df,
        "y_var": y_var,
        "cat_features": cat_features,
        "num_features": num_features,
        "aggregate_train_set": aggregate_train_set,
        "show_plot": show_plot,
        "sub_dir": sub_dir,
        "early_stop": early_stop,
    }

    preds_agg_df, model_rec_df, rmse_set_year_df, rmse_set_df = get_recommendations_cv(
        **args_dict
    )
    preds_agg_test = preds_agg_df.loc[preds_agg_df["set"] == "test"]

    model_rec_paired_df, metrics_sum_df = get_metrics_run(
        benchmark_rec_df, model_rec_df, preds_agg_test, by_year=False
    )

    if isinstance(method_group_choice, list):
        method, y_var, features = method_group_choice
    elif isinstance(features, list):
        num_feat_to_use = len(features)
        features = f"manual_{num_feat_to_use}"
        method = "catboost"
    elif num_feat_to_use is not None:
        features = f"{features}_{num_feat_to_use}"
        method = "catboost"

    metrics_sum_df[["method", "group", "choice"]] = (
        method,
        y_var,
        features,
    )
    methods_sum_df = add_to_methods_table(metrics_sum_df, methods_sum_df)

    # Also get metrics by year
    paired_year_df, metrics_year_df = get_metrics_run(
        benchmark_rec_df, model_rec_df, preds_agg_test, by_year=True
    )

    return preds_agg_df, model_rec_paired_df, methods_sum_df, metrics_year_df


def exclude_zone(df, exclude_df):
    # Perform an anti-join to exclude the rows in perf_df that match the combinations
    df_filtered = pd.merge(
        df, exclude_df, on=["scenario"], how="left", indicator=True
    )

    # Keep only the rows where the combination was not found (i.e., '_merge' == 'left_only')
    df_filtered = df_filtered[df_filtered["_merge"] == "left_only"].copy()

    # Drop the '_merge' column used for filtering
    df_filtered = df_filtered.drop(columns=["_merge"])
    return df_filtered


def get_metrics_summary(preds_test_df, info_df):
    # Duplicate dataset to get country metrics
    metrics_df = (
        preds_test_df.groupby(["id_trial", "year"])
        .apply(
            lambda group: pd.Series(
                {
                    "corr_rank": spearman_corr_grp(group),
                    "top_5_score": get_top_5_grp(group),
                    "top_10_score": get_top_10_grp(group),
                    "n": len(group),
                }
            ),
            include_groups=False,
        )
        .reset_index()
        .sort_values("n", ascending=True)
    )
    metrics_df = pd.merge(metrics_df, info_df, how="left")

    metrics_country = metrics_df.copy()
    metrics_country["state_abbv"] = "US"
    metrics_all_df = pd.concat([metrics_df, metrics_country], ignore_index=True)

    # Add yield perfomance
    # metrics_df = pd.merge(metrics_df, perf_filt_df, how="left")

    # Aggregate metrics
    cols_agg = ["state_abbv"]
    metrics_sum_df = (
        metrics_all_df.groupby(cols_agg)[["corr_rank", "top_5_score", "top_10_score"]]
        .mean()
        .reset_index()
    )
    # Round columns (2 decimales)
    cols_round = metrics_sum_df.columns.difference(["state_abbv"])
    metrics_sum_df[cols_round] = metrics_sum_df[cols_round].astype(float).round(2)
    return metrics_sum_df


def plot_final_obs_vs_pred_performance(preds_test_df, crop, irrigate, sub_dir):
    g = (
        ggplot(preds_test_df, aes(x="yield_obs", y="yield_pred"))
        + geom_point(color=DAG_YELLOW, size=0.05)
        + geom_smooth(color=DAG_GREEN, method="lowess")
        + labs(
            x="Observed Yield (kg/ha)",
            y="Predicted Yield (kg/ha)",
            title="Obs. vs. Preds.",
        )
        + theme_ff()
        + theme(
            dpi=300,
            figure_size=[6, 3],
            title=element_text(
                margin={"b": 10},
            ),
            plot_margin=0.01,
            panel_spacing=0.05,  # Increase the spacing between panels
            # strip_background=element_text(padding={'b': 10, 't': 10})  # Increase padding of the facet labels
            # axis_text_x=element_text(angle=45),
        )
        # + facet_grid(".~y_var", scales="free")
        # + facet_wrap("~y_var", scales="free")
    )
    display(g)

    # Save the final combined plot to a directory
    g.save(
        f"/depot/ciampitti/data/mandrini/seed_rec_article/figures/{crop}/{sub_dir}/final_preds_vs_obs_free_{irrigate}.png",
        dpi=300,
    )


def explore_performance(
    features_agg_df,
    model_rec_paired_df,
    preds_agg_df,
    benchmark_rec_df,
    gsheet_obj,
    sheet_id,
):

    preds_test_df = preds_agg_df.loc[
        (preds_agg_df["set"] == "test")
        & (preds_agg_df["seen"] == 1)
        & (preds_agg_df["scn_selected"] == 1)
    ].copy()

    plot_final_obs_vs_pred_performance(preds_test_df, crop, irrigate, sub_dir)

    # Exclude from analysis
    exclude_df = pd.DataFrame(
        {
            "state_abbv": ["OH", "KS", "KS"],
            "rm_zone": [111, 115, 118],  # None represents NaN in rm_zone
        }
    )
    exclude_df = pd.DataFrame(
        {
            "state_abbv": [],
            "rm_zone": [],  # None represents NaN in rm_zone
        }
    )

    # By State--------------------------------------------------------------------
    info_df = features_agg_df[
        ["id_trial", "scenario", "year"]
    ].drop_duplicates()
    perf_df = model_rec_paired_df.drop("year", axis=1, errors="ignore")
    perf_df = pd.merge(perf_df, info_df, how="left")

    perf_filt_df = exclude_zone(perf_df, exclude_df)

    perf_sum_state = (
        perf_filt_df.groupby(["state_abbv"])
        .agg(yield_diff=("yield_diff", "mean"), trials_cnt=("id_trial", "nunique"))
        .reset_index()
    )  # .sort_values("yield_diff", ascending=False).reset_index()
    display(perf_sum_state)

    range_id, clear_end = f"sc_performance_{irrigate}!E3", "G20"
    response = pd_to_gsheets(
        perf_sum_state,
        gsheet_obj,
        sheet_id,
        range_id,
        clear_sheet=True,
        clear_range_id=f"{range_id}:{clear_end}",
        chunk_size=3000,
        verbose=True,
    )

    # By Year--------------------------------------------------------------------
    perf_sum_year = (
        perf_filt_df.groupby(["year"])
        .agg(yield_diff=("yield_diff", "mean"), trials_cnt=("id_trial", "nunique"))
        .reset_index()
    )  # .sort_values("yield_diff", ascending=False).reset_index()
    display(perf_sum_year)

    range_id, clear_end = f"sc_performance_{irrigate}!E23", "G32"
    response = pd_to_gsheets(
        perf_sum_year,
        gsheet_obj,
        sheet_id,
        range_id,
        clear_sheet=True,
        clear_range_id=f"{range_id}:{clear_end}",
        chunk_size=3000,
        verbose=True,
    )

    # By State x Year--------------------------------------------------------------------
    perf_sum_long = perf_filt_df.groupby(["state_abbv", "year"]).agg(
        yield_diff=("yield_diff", "mean")
    )
    perf_sum_wide = pd.pivot_table(
        perf_sum_long, index="state_abbv", columns="year", values="yield_diff"
    ).reset_index()
    perf_sum_wide.index.name
    display(perf_sum_wide)

    range_id, clear_end = f"sc_performance_{irrigate}!S3", "W11"
    response = pd_to_gsheets(
        perf_sum_wide,
        gsheet_obj,
        sheet_id,
        range_id,
        clear_sheet=True,
        clear_range_id=f"{range_id}:{clear_end}",
        chunk_size=3000,
        verbose=True,
    )

    # By Brand--------------------------------------------------------------------
    preds_test_filt_df = exclude_zone(preds_test_df, exclude_df)
    preds_test_filt_df["brand_name"] = (
        preds_test_filt_df["product_brand"].str.split("_").str[0]
    )
    preds_test_filt_df["res"] = (
        preds_test_filt_df["yield_obs"] - preds_test_filt_df["yield_pred"]
    )
    preds_test_filt_df["res_abs"] = abs(preds_test_filt_df["res"])

    preds_test_filt_df.groupby(["brand_name"]).agg(
        res=("res", "mean"), res_abs=("res_abs", "mean")
    )

    # Check average RM by RM zone-----------------------------------------------
    info_df = features_agg_df[
        ["product_brand", "rm", "id_trial", "rm_zone", "year", "state_abbv"]
    ].drop_duplicates()
    model_rec_tmp = model_rec_paired_df.drop("year", axis=1, errors="ignore")
    model_rec_tmp = pd.merge(model_rec_tmp, info_df, how="left")
    rec_rm_mean = (
        model_rec_tmp.groupby(["rm_zone"])
        .agg(rm=("rm", "mean"))
        .sort_values(
            "rm_zone", key=lambda x: pd.to_numeric(x, errors="coerce"), ascending=True
        )
        .reset_index()
    )
    display(rec_rm_mean)
    # Same for benchmark
    benchmark_rec_tmp = pd.merge(benchmark_rec_df, info_df, how="left")
    model_rec_rm = (
        benchmark_rec_tmp.groupby(["rm_zone"])
        .agg(rm=("rm", "mean"))
        .sort_values(
            "rm_zone", key=lambda x: pd.to_numeric(x, errors="coerce"), ascending=True
        )
        .reset_index()
    )
    display(model_rec_rm)

    # By RM --------------------------------------------------------------------
    perf_rm = (
        model_rec_tmp.groupby(["rm_zone"])
        .agg(yield_diff=("yield_diff", "mean"), trials_cnt=("id_trial", "nunique"))
        .reset_index()
        .sort_values(
            "rm_zone", key=lambda x: pd.to_numeric(x, errors="coerce"), ascending=True
        )
    )
    display(perf_rm)
    range_id, clear_end = f"sc_performance_{irrigate}!E34", "G45"
    response = pd_to_gsheets(
        perf_rm,
        gsheet_obj,
        sheet_id,
        range_id,
        clear_sheet=True,
        clear_range_id=f"{range_id}:{clear_end}",
        chunk_size=3000,
        verbose=True,
    )
    # Metrics --------------------------------------------------------------------
    info_df = features_agg_df[
        ["id_trial", "rm_zone", "year", "state_abbv"]
    ].drop_duplicates()
    metrics_df = (
        preds_test_df.groupby(["id_trial", "year"])
        .apply(
            lambda group: pd.Series(
                {
                    "corr_rank": spearman_corr_grp(group),
                    "top_5_score": get_top_5_grp(group),
                    "top_10_score": get_top_10_grp(group),
                    "n": len(group),
                }
            ),
            include_groups=False,
        )
        .reset_index()
        .sort_values("n", ascending=True)
    )
    metrics_df = pd.merge(metrics_df, info_df, how="left")
    # Add yield perfomance
    metrics_df = pd.merge(metrics_df, perf_filt_df, how="left")

    # Aggregate metrics
    cols_agg = ["scenario"]
    metrics_sum_df = (
        metrics_df.groupby(cols_agg)[
            ["corr_rank", "top_5_score", "top_10_score", "yield_diff"]
        ]
        .mean()
        .reset_index()
    )
    # Add yield perfomance

    ggplot(metrics_sum_df) + geom_point(aes(x="corr_rank", y="yield_diff"))

    # By Ranking Choice --------------------------------------------------------------------
    ranking_df = (
        preds_test_df.loc[(preds_test_df["set"] == "test")]
        .rename({"yield_kg_ha": "yield_model"}, axis=1)
        .copy()
    )
    ranking_df = pd.merge(ranking_df, info_df[["id_trial", "state_abbv"]], how="left")
    ranking_df["rm_zone"] = ranking_df["rm_zone"].astype(exclude_df["rm_zone"].dtype)
    ranking_df = exclude_zone(ranking_df, exclude_df)

    ranking_df["yield_rank"] = ranking_df.groupby(["id_trial", "year"])[
        "yield_pred"
    ].rank(ascending=False, method="first")

    rank_max = 10 if irrigate == 0 else 5
    ranking_df = ranking_df.loc[(ranking_df["yield_rank"] <= rank_max)].copy()

    # NATIONAL
    ranking_sum_nation = (
        ranking_df.groupby("yield_rank")["yield_model"].mean().reset_index()
    )  # .rename({"yield_model": "US"}, axis=1)
    ranking_sum_nation = ranking_sum_nation.T.reset_index()
    ranking_sum_nation.columns = ranking_sum_nation.iloc[
        0
    ]  # Set the first row as the column names
    ranking_sum_nation = ranking_sum_nation.drop(
        0
    )  # Drop the first row which is now the header
    ranking_sum_nation["state_abbv"] = "US"  # Add a placeholder for the state column
    ranking_sum_nation = ranking_sum_nation.drop("yield_rank", axis=1)
    # Add trial count
    nation_trial_cnt = ranking_df["id_trial"].nunique()
    ranking_sum_nation["trial_cnt"] = nation_trial_cnt

    # BY STATE
    ranking_sum_long = (
        ranking_df.groupby(["yield_rank", "state_abbv"])["yield_model"]
        .mean()
        .reset_index()
    )
    ranking_sum_states = pd.pivot_table(
        ranking_sum_long, index="state_abbv", columns="yield_rank", values="yield_model"
    ).reset_index()
    ranking_sum_states.columns.name = None

    # Add trial count
    trial_cnt = (
        ranking_df.groupby(["state_abbv"])["id_trial"]
        .nunique()
        .reset_index(name="trial_cnt")
    )
    ranking_sum_states = pd.merge(ranking_sum_states, trial_cnt, how="left")

    # Step 2: Ensure the columns align by reordering and renaming columns in ranking_sum_nation
    ranking_sum_nation.columns.name = None  # Remove any column name
    ranking_sum_nation = ranking_sum_nation[
        list(ranking_sum_states.columns)
    ]  # Reorder columns to match ranking_sum_states

    # Step 3: Concatenate the DataFrames
    ranking_sum_combined = pd.concat(
        [ranking_sum_nation, ranking_sum_states], ignore_index=True
    )

    assert (
        ranking_sum_states["trial_cnt"].sum() == nation_trial_cnt
    ), "Total trials do not add up"

    # Round columns (1 decimal)
    cols_round = ranking_sum_combined.columns.difference(["state_abbv", "trial_cnt"])
    ranking_sum_combined[cols_round] = (
        ranking_sum_combined[cols_round].astype(float).round(1)
    )

    # Add metrics
    metrics_sum_df = get_metrics_summary(preds_test_df, info_df)
    ranking_sum_combined = pd.merge(ranking_sum_combined, metrics_sum_df, how="left")

    display(ranking_sum_combined)

    range_id, clear_end = f"sc_performance_{irrigate}!AA27", "AC50"
    response = pd_to_gsheets(
        ranking_sum_combined,
        gsheet_obj,
        sheet_id,
        range_id,
        clear_sheet=True,
        clear_range_id=f"{range_id}:{clear_end}",
        chunk_size=3000,
        verbose=True,
    )


def plot_trial_map(info_locs_gdf3, trials_df3, sub_dir):
    # Load spatial data
    # counties = get_us_counties(coterminous=True).to_crs("epsg:5070")
    # counties["geometry"] = counties["geometry"].simplify(1000)
    # states_gdf = (
    #     get_us_states(coterminous=True)
    #     .to_crs("epsg:5070")
    #     .rename({"name_abbv": "state_abbv"}, axis=1)
    # )
    # lakes_gdf = get_great_lakes(coterminous=True).to_crs("epsg:5070")
    # rm_gdf = gpd.read_file(
    #     "/depot/ciampitti/data/mandrini/seed_rec_article/data/corn/rm_zones4.gpkg"
    # ).to_crs("EPSG:5070")
    # rm_gdf["rm_zone"] = (
    #     rm_gdf[["rm_min", "rm_max"]].mean(axis=1).astype(int).astype(str)
    # )
    # states_sel = (
    #     gpd.sjoin(
    #         states_gdf[["state_abbv", "geometry"]],
    #         info_locs_gdf3[["geometry", "id_trial"]],
    #         how="left",
    #         predicate="intersects",
    #     )
    #     .dropna()
    #     .groupby(["state_abbv", "geometry"])
    #     .agg(count=("id_trial", "count"))
    #     .reset_index()
    # )
    # states_sum = (
    #     info_locs_gdf3.groupby(["state_abbv"])
    #     .agg(count=("id_trial", "count"))
    #     .reset_index()
    # )

    # states_sum = states_sum.loc[states_sum["count"] > 10].copy()
    states_sel = states_gdf.loc[
        states_gdf["state_abbv"].isin(metrics_sum_df["state_abbv"])
    ]
    rm_state_gdf["rm_zone"] = rm_state_gdf["rm_zone"].astype(
        metrics_sum_df["rm_zone"].dtype
    )
    rm_plot_gdf = pd.merge(rm_state_gdf, metrics_sum_df, how="left")
    # Add EI ----------------------------------------------
    # ei_df = trials_df3[["id_trial", "ei_kg_ha"]].drop_duplicates()
    # locs_year_gdf = pd.merge(info_locs_gdf3, ei_df, on="id_trial", how="left")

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

    rm_roi = rm_plot_gdf.clip(roi_gdf)
    # rm_roi = rm_plot_gdf.loc[rm_roi["geometry"].area.round(1) / 1e10 > 0.2]

    # locs_year_gdf["geometry"] = locs_year_gdf["geometry"].centroid
    # # Add coordinates in 5070
    # locs_year_gdf["lat"] = locs_year_gdf["geometry"].y
    # locs_year_gdf["lon"] = locs_year_gdf["geometry"].x
    base_size = 11
    half_line = 1
    # One Map with locs per year---------------------
    g = (
        ggplot()
        + geom_map(rm_roi, aes(fill="yield_diff"), alpha=0.4, color=None)
        + geom_map(states_roi, fill=None, color="black", size=0.3)
        # + geom_point(
        #     locs_year_gdf,
        #     aes(x="lon", y="lat"),
        #     color="black",
        #     alpha=0.2,
        #     # shape="o",
        #     size=0.01,
        #     # show_legend={"alpha": False},
        # )
        # + geom_map(lakes_roi, fill="lightgrey")
        # + scale_fill_cmap("RdYlBu", limits=[250, 600], na_value="white")
        # + scale_fill_cmap("viridis", limits=[-50, 50], na_value="white")
        # + scale_alpha_continuous(limits=[min_acreage, 5000])
        # + labs(fill="Direct Income\n(usd/ac)\n")
        + coord_fixed()
        # + theme_void_legend(
        #     legend_position=(0.26, 0.22),
        #     # legend_background=element_blank(),
        #     # legend_title=element_text(),
        # )
        # + scale_fill_manual(values=DAG_palette)
        # + labs(
        #     title="Trials Distribution",
        #     fill="RM Zone",
        #     size="Mean Yield (kg/ha)",
        #     x="",
        #     y="",
        # )
        # + facet_wrap("~year", nrow=2)
        + theme_void()
        # + guides(
        #     fill=guide_legend(title="RM Zone", nrow=2, order=1),
        #     size=guide_legend(title="Mean Yield (kg/ha)", nrow=2, order=2),
        # )
        # + theme_map_legend_bottom()
        + theme(
            dpi=300,
            # panel_spacing=0.05,
            strip_text=element_text(
                color="black",
                size=base_size,
                va="top",
                ha="center",
                backgroundcolor="white",
            ),  # Strip text properties
            plot_margin=0.01,
            # -----
            legend_position="bottom",
            # legend_box="vertical",
            # legend_justification="left",  # Aligns legends to the left
            title=element_text(
                margin={"b": 20},
            ),
            legend_title=element_text(
                margin={"r": 20},
            ),
        )
    )
    display(g)

    g.save(
        f"/depot/ciampitti/data/mandrini/seed_rec_article/figures/corn/{sub_dir}/performance_yield_diff.png",
        dpi=300,
    )


# # --------------------------------------------------------------
# # Make Pipeline
# # --------------------------------------------------------------
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures
from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer


def get_preprocessing_pipelines():
    # cluster_simil = ClusterSimilarity(n_clusters=10, gamma=0.1, random_state=42)
    num_pipeline_median = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
    )

    num_pipeline_median_poly = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        PolynomialFeatures(degree=2, include_bias=False),  # Add polynomial features
    )

    cat_pipeline_onehot = make_pipeline(
        SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")
    )

    # Define the categorical pipeline using OrdinalEncoder
    cat_pipeline_ordinal = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OrdinalEncoder(),
    )

    return (
        num_pipeline_median,
        num_pipeline_median_poly,
        cat_pipeline_onehot,
        cat_pipeline_ordinal,
    )


def delete_parquet_files(dir_path):
    base_dir = base_dir = "/usr/local/tmp/test_loop/corn/multi_source"
    # Recursively find all parquet files in dir_path and its subdirectories
    parquet_files = glob.glob(
        os.path.join(base_dir, "**", "*yield_loss*.parquet"), recursive=True
    )

    # Loop through the list of parquet files and delete each one
    for parquet_file in parquet_files:
        try:
            os.remove(parquet_file)
            # print(f"Deleted: {parquet_file}")
        except Exception as e:
            print(f"Error deleting file {parquet_file}: {e}")


def rename_files():
    # Define the base directory
    base_dir = base_dir = "/usr/local/tmp/test_loop/corn/multi_source"
    glob.glob(base_dir + "/**/*", recursive=True)

    parquet_files = glob.glob(
        os.path.join(base_dir, "**", "*yield_loss_adj*.parquet"), recursive=True
    )
    # Loop through each parquet file
    parquet_file = parquet_files[1]
    for parquet_file in parquet_files:
        # Define the directory and original file name
        file_dir, original_file_name = os.path.split(parquet_file)

        # Define the new file name
        new_file_name = original_file_name.replace("_adj", "")

        # Define the full path to the new file
        new_file_path = os.path.join(file_dir, new_file_name)

        # Rename the file
        os.rename(parquet_file, new_file_path)

        print(f"Renamed '{parquet_file}' to '{new_file_path}'")


def find_duplicate_files(base_dir):
    # Define the base directory
    base_dir = base_dir = "/usr/local/tmp/test_loop/corn/multi_source"
    # Get all the parquet files in the specified directory and subdirectories
    parquet_files = glob.glob(os.path.join(base_dir, "**", "*.parquet"), recursive=True)

    # Dictionary to store file names and their corresponding paths
    file_map = list()

    file_duplicate = list()

    # Loop through each parquet file
    parquet_file = parquet_files[1]
    for parquet_file in parquet_files:
        # Get the file name without the full path
        file_name = os.path.basename(parquet_file)

        # If the file name is already in the dictionary, it means it's a duplicate
        if file_name in file_map:
            # If a duplicate is found, delete the current file
            print(f"Duplicate found: {parquet_file}")
            file_duplicate.append(parquet_file)
            # os.remove(parquet_file)
        else:
            # Otherwise, add the file name and its path to the dictionary
            file_map.append(parquet_file)

    print("Duplicate removal complete.")


def rename_files():
    # Define the base directory
    base_dir = base_dir = "/usr/local/tmp/test_loop/corn/multi_source"
    glob.glob(base_dir + "/**/*", recursive=True)

    parquet_files = glob.glob(
        os.path.join(base_dir, "**", "*yield_loss*.parquet"), recursive=True
    )
    # Loop through each parquet file
    parquet_file = parquet_files[1]
    for parquet_file in parquet_files:
        # Define the directory and original file name
        file_dir, original_file_name = os.path.split(parquet_file)

        # Define the new file name
        new_file_name = original_file_name.replace("\uf07c", "+")

        # Define the full path to the new file
        new_file_path = os.path.join(file_dir, new_file_name)

        # Rename the file
        os.rename(parquet_file, new_file_path)

        print(f"Renamed '{parquet_file}' to '{new_file_path}'")


def merge_folders(src_folder, dest_folder):
    # Loop through each subfolder in the source folder
    for subfolder in glob.glob(os.path.join(src_folder, "*")):
        # Extract the subfolder name
        subfolder_name = os.path.basename(subfolder)

        # Define the corresponding subfolder in the destination
        dest_subfolder = os.path.join(dest_folder, subfolder_name)

        # If the destination subfolder doesn't exist, create it
        if not os.path.exists(dest_subfolder):
            os.makedirs(dest_subfolder)

        # Loop through each file in the current subfolder
        for file in glob.glob(os.path.join(subfolder, "*.parquet")):
            # Define the file name
            file_name = os.path.basename(file)

            # Define the destination file path
            dest_file = os.path.join(dest_subfolder, file_name)

            # Copy the file if it doesn't already exist in the destination
            if not os.path.exists(dest_file):
                # shutil.copy2(file, dest_file)
                shutil.move(file, dest_file)
                print(f"Copied: {file} -> {dest_file}")
            else:
                print(f"Skipped (already exists): {dest_file}")

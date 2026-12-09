"""features.parquet (one row per plot record) -> features_agg_df.parquet (one row per
trial x genotype), the input of model fitting. Functions copied from the original
modelling utilities.

Usage: python aggregate_features.py --features <features.parquet> --out <new file>
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
from IPython.display import display

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "dev_code", "models_revised"))
import common as C  # noqa: E402
from dev_code.seeds_utils import get_feat_cols  # noqa: E402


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
    covs_agg = (
        features_df.groupby(cols_grp1, dropna=False)[cols_avg].mean().reset_index()
    )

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
            "scenario",
            "id_trial",
        ]
        covs_agg[covs_agg.duplicated(subset=subset_cols, keep=False)]

        features_df[features_df.duplicated(subset=subset_cols, keep=False)]

        filter_v = {
            "id_trial": "116559720211_1",
            # "state_abbv": "IN",
            "product_brand": "gdm_sut211580",
        }
        features_df.loc[
            (features_df[list(filter_v)] == pd.Series(filter_v)).all(axis=1)
        ]
        covs_agg.loc[(covs_agg[list(filter_v)] == pd.Series(filter_v)).all(axis=1)]

        subset_cols = ["scenario", "id_trial", "yield_kg_ha"]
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


def add_scenarios_balanced(crop, sub_dir, features_df):
    features_df["gdm_region_abbv"] = features_df["gdm_region"].str.split(" ").str[-1]
    # Extract the GDM region abbreviation
    maturity_df = features_df[
        ["gdm_region_abbv", "product_brand", "rm", "rm_group"]
    ].drop_duplicates()

    # Calculate the median RM per region to split the observations ~50/50.
    # We use transform to align the calculated median back to the original rows,
    # and round(1) to ensure the break is an exact value with one decimal.
    maturity_df["rm_break"] = (
        maturity_df.groupby("gdm_region_abbv")["rm"].transform("median").round(1)
    )
    # Assign groups: 'early' if RM is less than the break, else 'late'
    maturity_df["maturity"] = np.where(
        maturity_df["rm"] < maturity_df["rm_break"], "early", "late"
    )

    # Add rm_group stats
    maturity_df["rm_min"] = (
        maturity_df.groupby(["rm_group"])["rm"].transform("min").round(1)
    )
    maturity_df["rm_mean"] = (
        maturity_df.groupby(["rm_group"])["rm"].transform("mean").round(1)
    )
    maturity_df["rm_max"] = (
        maturity_df.groupby(["rm_group"])["rm"].transform("max").round(1)
    )

    # # For missing RM, assign them using the mean of the rm_group
    # maturity_df.loc[maturity_df["rm"].isna(), "maturity"] = np.nan
    # maturity_df.loc[(maturity_df["maturity"].isna()) & (maturity_df["rm_mean"] <= maturity_df["rm_break"]), "maturity"] = "early"

    maturity_sum_df = (
        maturity_df.groupby(
            [
                "gdm_region_abbv",
                "rm_group",
                "maturity",
                "rm_break",
                "rm_min",
                "rm_mean",
                "rm_max",
            ]
        )
        .agg(
            count=("product_brand", "count"),
        )
        .reset_index()
    )

    # Some RM groups are assigned to more than one maturity. Assign each rm group to only one maturity on a given region
    maturity_sum_df.sort_values(
        ["gdm_region_abbv", "rm_group", "count"], ascending=False, inplace=True
    )
    maturity_sum_df.drop_duplicates(
        subset=["gdm_region_abbv", "rm_group"], keep="first", inplace=True
    )

    # Merge the assigned maturity to features
    features_df2 = pd.merge(
        features_df,
        maturity_sum_df[["gdm_region_abbv", "rm_group", "maturity"]],
        on=["gdm_region_abbv", "rm_group"],
        how="left",
    )

    if False:
        (
            features_df2.groupby(["gdm_region_abbv", "maturity"])
            .agg(
                rm_min=("rm", "min"),
                rm_max=("rm", "max"),
                trials_tot_cnt=("id_trial", "nunique"),
                years_nunique=("year", "nunique"),
            )
            .reset_index()
        )
        filter_v = {
            "gdm_region_abbv": "WEST",
            # "state_abbv": "IN",
            # "maturity": "late"
        }
        features_df2.loc[
            (features_df2[list(filter_v)] == pd.Series(filter_v)).all(axis=1)
        ]

        maturity_sum_df.loc[
            (maturity_sum_df[list(filter_v)] == pd.Series(filter_v)).all(axis=1)
        ].sort_values("rm_mean")

    # Now each trial splits into two maturities
    features_df2["id_trial"] = np.where(
        ~features_df2["maturity"].isna(),
        features_df2["id_trial"].astype(str) + "_" + features_df2["maturity"],
        features_df2["id_trial"],
    )

    # Aggregate to verify counts, minimums, and maximums
    scenarios_df = (
        features_df2.groupby(["gdm_region_abbv", "maturity"], dropna=False)
        .agg(
            rm_min=("rm", "min"),
            rm_max=("rm", "max"),
            # break_point=("rm_break", "first"),
            count=("product_brand", "size"),
        )
        .sort_values(["gdm_region_abbv", "rm_min"], ascending=[True, True])
        .reset_index()
    )

    # Filter out scenarios with 300 or fewer observations
    scenarios_df = scenarios_df.loc[scenarios_df["count"] > 300].copy()

    # Create the final scenario string label
    scenarios_df["scenario"] = (
        scenarios_df["gdm_region_abbv"] + "_" + scenarios_df["maturity"]
    )

    # Merge the valid scenarios back into the main DataFrame.
    # Keeping how="left" to match your original logic (rows with count < 300 will have NaN scenario)
    features_df2 = pd.merge(
        features_df2,
        scenarios_df[["gdm_region_abbv", "maturity", "scenario"]],
        on=["gdm_region_abbv", "maturity"],
        how="left",
    )

    return features_df2


def aggregate(features_df, crop="soybeans", sub_dir="article"):
    # --------------------------------------------------------------
    # Some varieties were repeated because of how GDM does the scenarios, with overlapping RMs
    subset_cols = ["id_loc", "id_trial", "product_brand", "yield_kg_ha"]
    features_df = features_df.drop_duplicates(
        subset=subset_cols, keep="first"
    ).reset_index(drop=True)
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
        features_df = features_df.loc[features_df["irrigate"] == str(irrigate)].copy()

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
        display(features_df.isna().sum(axis=0).sort_values(ascending=False).head(10))
        print("Columns to drop:", cols_to_drop)
        # Drop these columns from the DataFrame
        features_df = features_df.drop(columns=cols_to_drop)

    # Add Total Period Features ----------------------------------------------
    features_df["prcp_M1_4"] = features_df.filter(regex=r"prcp_M\d{1}$").sum(axis=1)
    features_df["srad_sum_M1_4"] = features_df.filter(regex=r"srad_sum_M\d{1}$").sum(
        axis=1
    )

    # Add scenarios ----------------------------------------------
    features_df = add_scenarios_balanced(crop, sub_dir, features_df)

    # Check that id_loc x year is equal to id_trial ----------------------------------
    check_b = len(features_df[["id_loc", "id_trial", "year"]].drop_duplicates()) == len(
        features_df["id_trial"].unique()
    )
    assert check_b, "There is issue with id columns"
    if False:
        df = features_df[["id_loc", "id_trial", "maturity", "year"]].drop_duplicates()
        df[df.duplicated(subset=["id_trial"], keep=False)]

    # Get features dict ------------------------------------------------------------------------
    num_attribs_all, feat_dict = get_feat_cols(features_df)
    # ----------------------------------------------------------------------------------------------
    # Aggregate Yield for same product
    features_agg_df = aggregate_reps(features_df, feat_dict)

    # ----------------------------------------------------------------------------------------------

    # Add the seen flag
    features_agg_df = C.add_seen_combinations(features_agg_df)
    features_agg_df["scn_selected"] = 1
    key = ["product_brand", "id_loc", "id_trial", "year"]
    assert not features_agg_df.duplicated(subset=key).any(), "aggregation problem"
    return features_agg_df


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    assert not os.path.exists(args.out), f"exists, not overwriting: {args.out}"
    out = aggregate(pd.read_parquet(args.features))
    out.to_parquet(args.out)
    print(f"{out.shape} -> {args.out}")


if __name__ == "__main__":
    main()

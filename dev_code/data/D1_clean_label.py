import sys
import pandas as pd
import numpy as np
import re

sys.path.append("/home/mandrini/repositories/")
sys.path.insert(0, "/home/mandrini/repositories/seed_rec_revision_v2")
from dev_code.seeds_utils import *
from dev_code.data.A1_prepare_locs import *
from ds_utils.utils import check_and_make_directory

# Set folders
# sub_dir, crop = "article", "corn"
sub_dir, crop = "article", "soybeans"
pd.set_option("display.max_columns", 100)


def clean_labels(crop, sub_dir):
    load_df = pd.read_parquet(
        f"/depot/ciampitti/data/mandrini/yield_scraping/gdm/{crop}/trials.parquet"
    )
    display(load_df["source_name"].value_counts())

    # Save intial count before cleaning
    trials_df = load_df.copy()
    initial_rows = len(load_df)
    print(f"Initial rows: {initial_rows}")

    # Create trial_id
    trials_df["id_trial"] = trials_df["id_trial"].astype(str).str.strip()
    initial_count_df = (
        trials_df.groupby("year").agg(initial_cnt=("id_trial", "nunique")).reset_index()
    )

    # Drop discarded plots --------------------------------------------------------
    trials_df = trials_df.loc[trials_df["yield_kg_ha"] > 100].copy()

    # --------------------------------------------------------------
    # Clean Product String
    # --------------------------------------------------------------
    trials_df["product_clean"] = clean_string(trials_df["product"])
    # trials_df["brand_name"] = clean_string(trials_df["brand_name"])

    # --------------------------------------------------------------
    # Fix Wrong Splits (The product has part of the brand)
    # --------------------------------------------------------------
    # trials_df = split_brand_from_product_str(trials_df)

    # --------------------------------------------------------------
    # Merge Brands that are the same one
    # --------------------------------------------------------------
    # trials_df["brand_name"] = combine_brand_names(trials_df)

    if False:  # Export for checking
        df = trials_df["brand_name"].value_counts().reset_index()
        df = df.loc[df["count"] > 10].sort_values("brand_name").reset_index(drop=True)

        df.to_excel(
            f"/home/mandrini/repositories/seed_rec_revision_v2/data_work/data/brands_explore_{crop}.xlsx",
            index=False,
        )
        # Find prododucts for a brand to google the correct brand name
        brand_str = "prairie"
        sum1 = (
            trials_df.loc[trials_df["brand_name"] == brand_str]
            .groupby(["source_name", "brand_name", "product"])
            .size()
            .sort_values(ascending=False)
        )
        # display(sum1)

        # Find prododucts for a brand to google the correct brand name
        sum2 = (
            trials_df.loc[trials_df["brand_name"].str.contains(brand_str)]
            .groupby(["source_name", "brand_name", "product"])
            .size()
            .sort_values(ascending=False)
        )
        display(sum2)

    # --------------------------------------------------------------
    # Remove Trait from end of product
    # --------------------------------------------------------------
    # trials_df = strip_trait(trials_df, crop)
    trials_df.rename({"trait": "pack"}, axis=1, inplace=True)
    # --------------------------------------------------------------
    # Add Product Brand
    trials_df["product_brand"] = get_product_brand(trials_df)

    # --------------------------------------------------------------
    # Fix Ambiguous RM
    # --------------------------------------------------------------
    # Fill missing RM values with the mean RM of the same rm_group
    # brand_df = (
    #     trials_df.groupby(
    #         ["product", "product_type", "pack", "rm", "rm_group"], dropna=False
    #     )
    #     .size()
    #     .sort_values(ascending=False)
    #     .reset_index(name="count")
    # )

    # brand_df.loc[brand_df["rm"].isna(), "rm"] = brand_df.groupby("rm_group")[
    #     "rm"
    # ].transform("mean")

    # trials_df = pd.merge(
    #     trials_df.drop("rm", axis=1), brand_df.drop("count", axis=1), how="left"
    # )
    if False:
        trials_df.loc[trials_df["rm"].isna()]
        brand_df.loc[brand_df["rm"].isna()]

    assert (
        trials_df.groupby("product")["rm"]
        .nunique()
        .sort_values(ascending=False)
        .head(20)
        <= 1
    ).all(), "There are products with more than 1 RM, please review the data and the get_product_brand function."

    trials_df["rm"].describe()  # Take a look

    # Clean extreme values that are clearly wrong
    if crop == "corn":
        trials_df.loc[~trials_df["rm"].between(60, 150), "rm"] = np.nan
        trials_df["rm"] = trials_df["rm"].round(0)
    else:
        trials_df.loc[(~trials_df["rm"].between(-1, 10))]
        trials_df.loc[(~trials_df["rm"].between(-1, 10)), "rm"] = np.nan

        trials_df["rm"] = trials_df["rm"].round(1)

    # Filter those with > 1 rm
    idx_issues = trials_df.groupby("product_brand")["rm"].transform("nunique") > 1
    rm_issues_df = trials_df.loc[idx_issues].copy().sort_values("year", ascending=True)

    # rm_issues_df2 = (
    #     rm_issues_df[["product_brand", "rm", "year"]]
    #     .drop_duplicates(subset=["product_brand", "rm"], keep="last")
    #     .sort_values("product_brand")
    #     .dropna(subset=["rm"], how="all")
    # )

    # # The differences are small. Get the mean of the RM
    # rm_fix_df = (
    #     rm_issues_df2.groupby("product_brand")
    #     .agg(rm_fix=("rm", "mean"))
    #     .astype(float)
    #     .reset_index()
    # )

    # trials_df = pd.merge(trials_df, rm_fix_df, how="left")

    # trials_df["rm"] = trials_df["rm_fix"].combine_first(trials_df["rm"])
    # trials_df.drop("rm_fix", axis=1, inplace=True)

    if False:
        filter_v = {
            # "product_brand": "beck_6948",
            "product_clean": "6948"
        }
        trials_df.loc[(trials_df[list(filter_v)] == pd.Series(filter_v)).all(axis=1)]
        trials_df.loc[trials_df["product_clean"].str.contains("6948")]
        trials_df.loc[trials_df["rm"].isna()]

    # Fill NaN values within each group using forward fill and backward fill
    trials_df["rm"] = trials_df.groupby("product_brand")["rm"].transform(
        lambda x: x.ffill().bfill()
    )

    # trials_df.loc[trials_df["rm2"] != trials_df["rm"], ["rm", "rm2"]]

    if False:
        # Inspect if all sources have RM information
        summary_df = (
            trials_df.groupby("source_name")
            .agg(
                rm_info=("rm", lambda x: (x > 0).sum()),  # Count of rows where rm > 0
                total_count=("rm", "size"),  # Total count of rows by source_name
            )
            .reset_index()
            .sort_values("total_count", ascending=False)
        )
        summary_df["rm_prop"] = summary_df["rm_info"] / summary_df["total_count"]
        display(summary_df)

    # ----------------------------------------------------------------------------------------------
    # Fill Trait
    # trials_df.loc[trials_df["trait"].isin(["none", "other", ""]), "trait"] = np.nan
    # trials_df["trait"].value_counts()
    # ----------------------------------------------------------------------------------------------
    # Check that product_brand is unique and safe to use as replacement of product_clean x brand_name
    # This also tests that each product_brand has a unique RM
    test1 = (
        trials_df[["brand_name", "product_clean", "product_brand", "rm"]]
        .drop_duplicates()
        .dropna()
    )
    test2 = test1[["brand_name", "product_clean"]].drop_duplicates()

    assert len(test1) == len(
        test2
    ), "There is an issue with the product_brand columns, or RM"

    if False:
        test1.groupby(["brand_name", "product_clean"]).size().describe()

        test1["n"] = test1.groupby(["brand_name", "product_clean"])["rm"].transform(
            "count"
        )
        test1["n"].describe()
        test1.loc[test1["n"] > 1]

    # ----------------------------------------------------------------------------------------------
    # Manual Correction (checked online)
    # trials_df.loc[trials_df["product_brand"] == "beck_6948", "rm"] = 115

    # ----------------------------------------------------------------------------------------------
    # Save final file, convert dtypes and drop unnecesary columns.
    save_trials(trials_df, initial_rows, initial_count_df, crop, sub_dir)


if __name__ == "__main__":
    clean_labels(crop, sub_dir)

import os
import sys
import numpy as np
import pandas as pd
import geopandas as gpd
from plotnine import *
from IPython.display import display

sys.path.append("/home/mandrini/repositories/ds_utils/")


from utils import *

pd.set_option("display.max_rows", 20)

sys.path.append("/home/mandrini/repositories/")

from dagtools.dagtools.utils.plotting import DAG_palette,DAG_GREEN, DAG_RED, theme_ff
from dagtools.dagtools.utils.gsheets import pd_to_gsheets
sys.path.insert(0, "/home/mandrini/repositories/seed_rec_revision_v2")
from dev_code.data.nosheets import get_gsheets_connector, pd_to_gsheets

# ---------------------------------------------------------------------------------------------------------------
# D3 Clean Outliers Functions
# ---------------------------------------------------------------------------------------------------------------

colors_dict = {
    0: DAG_GREEN,
    1: DAG_RED,
}
labels_dict = {
    0: "Not Outlier",
    1: "Outlier",
}


def add_locs_info_to_trials(trials_df2, info_locs_gdf2):

    # Add some Locs Information ----------------------------------------
    cols_info = [
        "id_trial",
        "id_loc",
        "id_loc_orig",
        "year",
        "irrigate",
        "rm_zone",
        "state_abbv",
        "gdm_region",
        "plant_doy",
        "plant_moy",
        "farm_lat",
        "farm_lon",
        "coords_source",
        "source_name",
    ]
    cols_info = list(set(cols_info).intersection(info_locs_gdf2.columns))

    info_df = info_locs_gdf2[cols_info].rename(
        {"farm_lat": "lat", "farm_lon": "lon"}, axis=1
    )
    # info_df["plant_doy"] = info_df["plant_date"].dt.dayofyear

    trials_df2 = pd.merge(trials_df2, info_df, how="left")

    assert trials_df2["lat"].isna().sum() == 0, "There are missing latitudes"

    if False:
        [i for i in info_locs_gdf2.columns if i not in cols_info]
        trials_df2.loc[trials_df2["lat"].isna(), "source_name"].value_counts()
        trials_df2.loc[trials_df2["rm"].isna(), "source_name"].value_counts()
        trials_df2.loc[trials_df2["moisture"].isna(), "source_name"].value_counts()
        trials_df2.loc[trials_df2["lat"].isna(), "id_trial"].unique()

        info_df.loc[info_df["id_trial"] == "203393"]
        info_locs_gdf2.loc[info_locs_gdf2["id_trial"] == "203393"]
        trials_df2.loc[trials_df2["id_trial"] == "203393"]

    return trials_df2


def flag_low_count(trials_df2):
    product_nunique = trials_df2.groupby(
        ["state_abbv", "rm_zone", "year", "id_trial", "id_loc", "source_name"]
    )["product_brand"].transform("nunique")

    trials_df2["flag_low_cnt"] = np.where(product_nunique <= 8, 1, 0)
    return trials_df2


# --------------------------------------------------------------
# Products Count Per Trial
# --------------------------------------------------------------
def plot_product_count(trials_df2, gsheet_obj, sheet_id, crop, sub_dir):
    trial_sum_df = (
        trials_df2.groupby(
            ["state_abbv", "rm_zone", "year", "id_trial", "id_loc", "source_name"]
        )
        .agg(
            yield_min=("yield_kg_ha", "min"),
            yield_mean=("yield_kg_ha", "mean"),
            yield_max=("yield_kg_ha", "max"),
            product_nunique=("product_brand", "nunique"),
            plots_cnt=("product_brand", "count"),
        )
        .sort_values("plots_cnt", ascending=False)
        .reset_index()
    )

    g = (
        ggplot(trial_sum_df, aes(x="product_nunique"))
        + geom_histogram(binwidth=5, fill=DAG_GREEN, color="black", alpha=1)
        + labs(
            title="Distribution of Unique Products per Trial",
            x="Count of Products",
            y="Number of Trials",
        )
        + scale_x_continuous(
            breaks=range(0, trial_sum_df["product_nunique"].max() + 1, 20)
        )
        + theme_ff()
        + theme(
            figure_size=(5, 3),
            # axis_title=element_text(size=14),
            # axis_text=element_text(size=10),
            # title=element_text(size=16),
        )
    )
    display(g)
    g.save(
        f"/home/mandrini/repositories/seed_rec_revision_v2/data_work/figures/{crop}/{sub_dir}/product_cnt_hist.png",
        dpi=300,
    )

    # Export source summary -----------------------------------------------------------------
    source_sum_df = (
        trial_sum_df.groupby("source_name")
        .agg(
            product_nunique_mean=("product_nunique", "mean"),
            plots_cnt_mean=("plots_cnt", "mean"),
            plots_cnt_total=("plots_cnt", "sum"),
        )
        .sort_values("plots_cnt_total", ascending=False)
        .reset_index()
    )
    display(source_sum_df)

    if sub_dir == "article":
        range_id = "source_desc!A20"  # Tab
        clear_range_id = f"{range_id}:E50"  # Tab

    response = pd_to_gsheets( #checked
        source_sum_df,
        gsheet_obj,
        sheet_id,
        range_id,
        clear_sheet=True,
        clear_range_id=clear_range_id,
        chunk_size=3000,
        verbose=True,
    )

    # Export source by year -----------------------------------------------------------------
    source_year_sum_df = (
        trials_df2.groupby(["source_name", "year"])
        .agg(
            product_nunique=("product_brand", "nunique"),
            plots_cnt=("product_brand", "count"),
        )
        .sort_values("plots_cnt", ascending=False)
        .reset_index()
    )
    source_year_wide = (
        pd.pivot_table(
            source_year_sum_df,
            index="source_name",
            columns="year",
            values="plots_cnt",
        )
        .reset_index()
        .fillna(0)
    )
    print("Plot counts per year")
    display(source_year_wide)
    if sub_dir == "article":
        range_id = "source_desc!F20"  # Tab
        clear_range_id = f"{range_id}:M50"  # Tab

    response = pd_to_gsheets(
        source_year_wide,
        gsheet_obj,
        sheet_id,
        range_id,
        clear_sheet=True,
        clear_range_id=clear_range_id,
        chunk_size=3000,
        verbose=True,
    )


def plot_yield_vs_moisture(trials_df2, crop, sub_dir):
    g = (
        ggplot(
            trials_df2,
            aes(
                x="moisture",
                y="yield_kg_ha",
                # color="location_name",
                color="factor(year)",
            ),
        )
        + geom_point(size=0.01)
        + geom_smooth(color="black")
        + xlim(5, 30)
        + labs(
            title="Adj. Yield (15.5%) vs. Grain Moisture",
            x="Moisture (%)",
            y="Yield (kg/ha)",
            color="",
        )
        + theme_ff()
        + scale_colour_manual(values=DAG_palette)
        + facet_wrap("~year")
        + theme(
            # figure_size=(10, 6),
            axis_title=element_text(size=14),
            axis_text=element_text(size=10),
            title=element_text(size=16),
            legend_position="none",
        )
    )
    display(g)
    g.save(
        f"/home/mandrini/repositories/seed_rec_revision_v2/data_work/figures/{crop}/{sub_dir}/yield_vs_moisture.png",
        dpi=300,
    )


# --------------------------------------------------------------
# irrigated Functions
# --------------------------------------------------------------


def fix_irrigate1(trials_df2, info_locs_gdf2, crop):
    """
    If a trial yields very close to the irrigate yield in that state x rm, assumed irrageted, and viceversa
    """
    initial_len = len(trials_df2)

    # print(trials_df2["irrigate"].apply(type).value_counts())

    # Fix Irrigate column
    trials_df2["irrigate"] = trials_df2["irrigate"].astype(float).fillna(-1).astype(int)
    trials_df2["irrigate"] = trials_df2["irrigate"].astype(str)
    display(trials_df2["irrigate"].value_counts())

    # Aggregate yields by loc
    sum_trial_df = (
        trials_df2.groupby(
            ["state_abbv", "rm_zone", "id_trial", "id_loc", "year", "irrigate"]
        )
        .agg(
            yield_kg_ha=("yield_kg_ha", "mean"),
            product_cnt=("product_brand", "nunique"),
        )
        .reset_index()
    )

    assert (
        len(
            trials_df2.loc[
                ~trials_df2["id_trial"].isin(sum_trial_df["id_trial"].unique())
            ]
        )
        == 0
    ), "Missing id trials"

    # Aggregate yields by rm x state
    sum_rm_df = (
        sum_trial_df.groupby(["state_abbv", "rm_zone", "year", "irrigate"])
        .agg(yield_kg_ha=("yield_kg_ha", "mean"), trial_cnt=("id_loc", "nunique"))
        .reset_index()
    )

    sum_rm_wide = pd.pivot_table(
        sum_rm_df[sum_rm_df["trial_cnt"] >= 1],
        index=["state_abbv", "rm_zone", "year"],
        columns="irrigate",
        values="yield_kg_ha",
    )
    # Add missing columns if necessary
    irrigate_levels = ["-1", "0", "1"]
    for level in irrigate_levels:
        if level not in sum_rm_wide.columns:
            sum_rm_wide[level] = np.nan

    # Rename columns
    rename_map = {"-1": "rm_na_bu_ac", "0": "rm_nirr_bu_ac", "1": "rm_irr_bu_ac"}
    sum_rm_wide = sum_rm_wide.rename(columns=rename_map)

    # Ensure consistent column order
    sum_rm_wide = sum_rm_wide[["rm_na_bu_ac", "rm_nirr_bu_ac", "rm_irr_bu_ac"]]

    # Check if any column is all NaN
    if sum_rm_wide.isna().all().any():
        return trials_df2, info_locs_gdf2

    sum_rm_wide = sum_rm_wide.reset_index().dropna(subset="rm_na_bu_ac")
    sum_rm_wide["rm_irr_effect"] = (
        sum_rm_wide["rm_irr_bu_ac"] - sum_rm_wide["rm_nirr_bu_ac"]
    )

    # Define thresholds based on crop type
    if crop == "corn":
        high_threshold = 50 * 62.77  # Convert kg/ha to kg/ha
        low_threshold = 10 * 62.77
    elif crop == "soybeans":
        high_threshold = 20 * 67.25
        low_threshold = 5 * 67.25

    # Filter regions where irrigation has a clear effect
    sum_rm_wide = sum_rm_wide.loc[sum_rm_wide["rm_irr_effect"] > high_threshold].drop(
        ["rm_na_bu_ac", "rm_irr_effect"], axis=1
    )
    # Only keep those where rm_nirr_bu_ac < rm_irr_bu_ac
    sum_rm_wide = sum_rm_wide.loc[
        (sum_rm_wide["rm_nirr_bu_ac"] < sum_rm_wide["rm_irr_bu_ac"])
    ].reset_index(drop=True)

    # Merge back to trials summary
    sum_trial_df = pd.merge(
        sum_trial_df, sum_rm_wide, how="left", on=["state_abbv", "rm_zone", "year"]
    )
    sum_trial_df["trial_rm_irr_diff"] = (
        sum_trial_df["yield_kg_ha"] - sum_trial_df["rm_irr_bu_ac"]
    )
    sum_trial_df["trial_rm_nirr_diff"] = (
        sum_trial_df["yield_kg_ha"] - sum_trial_df["rm_nirr_bu_ac"]
    )
    # ----------------------------------------------------------------------------------------------
    # NOTE: # Remember that if they have rm_irr_bu_ac yield is because there is a large irrigation effect
    # ----------------------------------------------------------------------------------------------

    # Fill unknowns --------------------------------------------------------
    # If yields are higher than slightly below the irr yield, make it irrigated
    idx = (sum_trial_df["irrigate"] == "-1") & (
        sum_trial_df["trial_rm_irr_diff"] > -low_threshold
    )
    sum_trial_df.loc[idx, "irrigate"] = "1"

    # If yields are lower than slightly above the nirr yield, make it irrigated
    idx = (sum_trial_df["irrigate"] == "-1") & (
        sum_trial_df["trial_rm_nirr_diff"] < low_threshold
    )
    sum_trial_df.loc[idx, "irrigate"] = "0"

    # If yield is way more than nirr yield, assume irr
    idx = (sum_trial_df["irrigate"] == "-1") & (
        sum_trial_df["trial_rm_nirr_diff"] > high_threshold
    )
    sum_trial_df.loc[idx, "irrigate"] = "1"

    # If yield is way below irr yield, assume nirr
    idx = (sum_trial_df["irrigate"] == "-1") & (
        sum_trial_df["trial_rm_irr_diff"] < -high_threshold
    )
    sum_trial_df.loc[idx, "irrigate"] = "0"

    if False:
        cols_see = [
            "state_abbv",
            "rm_zone",
            "irrigate",
            "yield_kg_ha",
            "rm_nirr_bu_ac",
            "rm_irr_bu_ac",
            "trial_rm_irr_diff",
            "trial_rm_nirr_diff",
        ]
        sum_trial_df.loc[idx, cols_see]

    # Check for inconsistencies: locs that say non-irrigated but have high yields, and viceversa ------------

    # 1) "Non-irrigated locs that seem irrigate"
    idx = (sum_trial_df["irrigate"] == "0") & (
        sum_trial_df["trial_rm_irr_diff"] > -low_threshold
    )
    sum_trial_df.loc[idx, "irrigate"] = "-1"

    # 2) "irrigated locs that seem non-irrigate"
    idx = (sum_trial_df["irrigate"] == "1") & (
        sum_trial_df["trial_rm_nirr_diff"] < low_threshold
    )
    sum_trial_df.loc[idx, "irrigate"] = "-1"

    trials_df2.rename({"irrigate": "irrigate_old"}, axis=1, inplace=True)
    trials_df2 = pd.merge(
        trials_df2,
        sum_trial_df[["state_abbv", "rm_zone", "id_trial", "year", "irrigate"]],
    )
    # ------------------------------------------------------------------
    # Assume not irrigated if State x RM doesn't have many irrigated trials
    # ------------------------------------------------------------------
    # Fix Irrigate column
    info_locs_gdf2["irrigate"] = (
        info_locs_gdf2["irrigate"].astype(float).fillna(-1).astype(int)
    )
    info_locs_gdf2["irrigate"] = info_locs_gdf2["irrigate"].astype(str)
    # display(info_locs_gdf2["irrigate"].value_counts())

    irr_df = (
        info_locs_gdf2.groupby(["state_abbv", "rm_zone"])["irrigate"]
        .value_counts()
        .reset_index()
    )
    irr_wide = pd.pivot_table(
        irr_df, index=["state_abbv", "rm_zone"], columns="irrigate"
    ).fillna(0)
    irr_wide.columns = irr_wide.columns.droplevel()
    irr_wide.columns = ["rm_na_cnt", "rm_nirr_cnt", "rm_irr_cnt"]
    irr_wide.reset_index(inplace=True)
    irr_wide["total"] = irr_wide["rm_nirr_cnt"] + irr_wide["rm_irr_cnt"]
    irr_wide["no_prop"] = irr_wide["rm_nirr_cnt"] / irr_wide["total"]
    irr_wide["yes_prop"] = irr_wide["rm_irr_cnt"] / irr_wide["total"]
    irr_wide.sort_values("no_prop", ascending=False, inplace=True)
    irr_wide = irr_wide.loc[(irr_wide["rm_na_cnt"] > 0)].copy()
    # display(irr_wide.head(15))

    no_irr_df = irr_wide.loc[
        (irr_wide["rm_na_cnt"] > 0) & (irr_wide["no_prop"] > 0.9)
    ].copy()
    no_irr_df = no_irr_df[["state_abbv", "rm_zone"]].copy()
    no_irr_df["irrigate_fix"] = "0"

    irr_wide.loc[
        (irr_wide["rm_na_cnt"] > 0)
        & ((irr_wide["no_prop"] > 0.9) | (irr_wide["yes_prop"] > 0.9))
    ].copy()

    trials_df2 = pd.merge(
        trials_df2, no_irr_df, how="left", on=["state_abbv", "rm_zone"]
    )
    trials_df2.loc[
        (trials_df2["irrigate"] == "-1") & (trials_df2["irrigate_fix"] == "0"),
        "irrigate",
    ] = trials_df2["irrigate_fix"]
    trials_df2.drop("irrigate_fix", axis=1, inplace=True)

    assert len(trials_df2) == initial_len, "Output has different number of rows"
    display(trials_df2["irrigate"].value_counts())

    # Merge the final column to info_trials as well
    info_df = trials_df2[["id_trial", "irrigate"]].drop_duplicates()
    info_locs_gdf2.rename({"irrigate": "irrigate_old"}, axis=1, inplace=True)
    info_locs_gdf2 = pd.merge(info_locs_gdf2, info_df, how="left")
    assert (
        info_locs_gdf2["irrigate"].isna().sum() == 0
    ), "There are missing irrigate rows in info locs"
    return trials_df2, info_locs_gdf2


def fix_irrigate2(trials_df2, info_locs_gdf2, crop):
    """
    Imputes the 'irrigate' column in trials and location data based on yield performance
    within RM zones and irrigation effects for a given crop.

    Parameters:
    - trials_df2: DataFrame with trial results (must include 'irrigate', 'yield_kg_ha', etc.)
    - info_locs_gdf2: DataFrame with location-level metadata
    - crop: str, one of ["corn", "soybeans"]

    Returns:
    - trials_df2: updated trials DataFrame with imputed 'irrigate'
    - info_locs_gdf2: updated locations DataFrame with consistent 'irrigate'
    """
    from pandas.api.types import CategoricalDtype

    # --- Set up and validate
    initial_len = len(trials_df2)

    # Ensure 'irrigate' is standardized as string with "-1", "0", or "1"
    trials_df2["irrigate"] = (
        trials_df2["irrigate"].astype(float).fillna(-1).astype(int).astype(str)
    )

    # --- Step 1: Compute average yields at trial level
    sum_trial_df = (
        trials_df2.groupby(
            ["state_abbv", "rm_zone", "id_trial", "id_loc", "year", "irrigate"]
        )
        .agg(
            yield_kg_ha=("yield_kg_ha", "mean"),
            product_cnt=("product_brand", "nunique"),
        )
        .reset_index()
    )

    # --- Step 2: Compute average yields per RM group by irrigation level
    sum_rm_df = (
        sum_trial_df.groupby(["state_abbv", "rm_zone", "year", "irrigate"])
        .agg(yield_kg_ha=("yield_kg_ha", "mean"), trial_cnt=("id_loc", "nunique"))
        .reset_index()
    )

    # Pivot to wide format for irrigation levels
    sum_rm_wide = (
        sum_rm_df[sum_rm_df["trial_cnt"] >= 1]
        .pivot(
            index=["state_abbv", "rm_zone", "year"],
            columns="irrigate",
            values="yield_kg_ha",
        )
        .rename(
            columns={"-1": "rm_na_bu_ac", "0": "rm_nirr_bu_ac", "1": "rm_irr_bu_ac"}
        )
        .reset_index()
    )

    # Compute irrigation effect and filter only valid zones
    sum_rm_wide["rm_irr_effect"] = (
        sum_rm_wide["rm_irr_bu_ac"] - sum_rm_wide["rm_nirr_bu_ac"]
    )

    # Define crop-specific thresholds
    thresholds = {
        "corn": (10 * 62.77, 50 * 62.77),
        "soybeans": (5 * 67.25, 20 * 67.25),
    }
    low_thres, high_thres = thresholds[crop]

    # Filter zones with meaningful irrigation effect
    valid_rm = sum_rm_wide.query(
        "rm_irr_effect > @high_thres and rm_irr_bu_ac > rm_nirr_bu_ac"
    )

    # Merge RM-level reference back to trials
    sum_trial_df = sum_trial_df.merge(
        valid_rm, on=["state_abbv", "rm_zone", "year"], how="left"
    )
    sum_trial_df["trial_rm_irr_diff"] = (
        sum_trial_df["yield_kg_ha"] - sum_trial_df["rm_irr_bu_ac"]
    )
    sum_trial_df["trial_rm_nirr_diff"] = (
        sum_trial_df["yield_kg_ha"] - sum_trial_df["rm_nirr_bu_ac"]
    )

    # --- Step 3: Impute irrigation status for unknowns
    def assign_irrigate(row):
        if row["irrigate"] != "-1":
            return row["irrigate"]
        if pd.isna(row["rm_irr_bu_ac"]) or pd.isna(row["rm_nirr_bu_ac"]):
            return "-1"
        if row["trial_rm_irr_diff"] > -low_thres:
            return "1"
        if row["trial_rm_nirr_diff"] < low_thres:
            return "0"
        if row["trial_rm_nirr_diff"] > high_thres:
            return "1"
        if row["trial_rm_irr_diff"] < -high_thres:
            return "0"
        return "-1"

    sum_trial_df["irrigate"] = sum_trial_df.apply(assign_irrigate, axis=1)

    # --- Step 4: Flag inconsistencies and correct
    inconsistent_0 = (sum_trial_df["irrigate"] == "0") & (
        sum_trial_df["trial_rm_irr_diff"] > -low_thres
    )
    inconsistent_1 = (sum_trial_df["irrigate"] == "1") & (
        sum_trial_df["trial_rm_nirr_diff"] < low_thres
    )
    sum_trial_df.loc[inconsistent_0 | inconsistent_1, "irrigate"] = "-1"

    # Merge back to original trials_df2
    trials_df2.rename(columns={"irrigate": "irrigate_old"}, inplace=True)
    trials_df2 = trials_df2.merge(
        sum_trial_df[["state_abbv", "rm_zone", "id_trial", "year", "irrigate"]],
        on=["state_abbv", "rm_zone", "id_trial", "year"],
        how="left",
    )

    # --- Step 5: Final fix - zones with overwhelmingly non-irrigated trials
    info_locs_gdf2["irrigate"] = (
        info_locs_gdf2["irrigate"].astype(float).fillna(-1).astype(int).astype(str)
    )
    irr_df = (
        info_locs_gdf2.groupby(["state_abbv", "rm_zone"])["irrigate"]
        .value_counts()
        .unstack(fill_value=0)
    )

    # Rename columns if they exist
    irr_df.columns = irr_df.columns.astype(str)
    for col in ["-1", "0", "1"]:
        if col not in irr_df.columns:
            irr_df[col] = 0

    irr_df = irr_df.rename(
        columns={"-1": "rm_na_cnt", "0": "rm_nirr_cnt", "1": "rm_irr_cnt"}
    )
    irr_df["total"] = irr_df["rm_nirr_cnt"] + irr_df["rm_irr_cnt"]
    irr_df["no_prop"] = irr_df["rm_nirr_cnt"] / irr_df["total"]
    no_irr_df = irr_df[
        (irr_df["rm_na_cnt"] > 0) & (irr_df["no_prop"] > 0.9)
    ].reset_index()
    no_irr_df["irrigate_fix"] = "0"

    # Apply fix to remaining "-1" cases
    trials_df2 = trials_df2.merge(
        no_irr_df[["state_abbv", "rm_zone", "irrigate_fix"]], how="left"
    )
    trials_df2.loc[
        (trials_df2["irrigate"] == "-1") & (trials_df2["irrigate_fix"] == "0"),
        "irrigate",
    ] = "0"
    trials_df2.drop("irrigate_fix", axis=1, inplace=True)

    # Final validation and merge back to locs
    assert len(trials_df2) == initial_len, "Output row count mismatch"

    info_df = trials_df2[["id_trial", "irrigate"]].drop_duplicates()
    info_locs_gdf2.rename(columns={"irrigate": "irrigate_old"}, inplace=True)
    info_locs_gdf2 = info_locs_gdf2.merge(info_df, on="id_trial", how="left")
    assert (
        info_locs_gdf2["irrigate"].isna().sum() == 0
    ), "Missing irrigation values in locs"

    return trials_df2, info_locs_gdf2


def plot_yield_gap_by_source(trials_df2):
    irrigate, y_var = 0, "yield_gap"
    state_filt = "IA" if irrigate == 0 else "NE"
    trials_df2.loc[trials_df2["state_abbv"] == state_filt].groupby("brand_name")[
        y_var
    ].describe().sort_values("count", ascending=False)
    g = (
        ggplot(data=trials_df2.loc[trials_df2["state_abbv"] == state_filt])
        + geom_boxplot(
            aes(
                x="source_name",
                y=y_var,
                group="source_name",
            ),
            color=DAG_GREEN,
            # width=2,
            outlier_size=0.5,
            # position=position_dodge(1),
            # outlier_shape="",
        )
        # + ylim(0, 400)
        + labs(
            x="",
            y=y_var,
            # color="",
            title="Yield Distribution by Source (Iowa)",
        )
        # + scale_x_discrete(limits=x_lims)
        + facet_wrap("~year")
        + theme_ff()
        + theme(
            # figure_size=[6, 3],
            axis_text_x=element_text(angle=90, hjust=0.5),
        )
    )
    display(g)


# --------------------------------------------------------------
# Check Outliers Trial Level
# --------------------------------------------------------------
# def add_residuals_old(trials_df2):
#     trial_mean_s = trials_df2.groupby("id_trial")["yield_kg_ha"].transform("mean")
#     trials_df2["yield_gap"] = trials_df2["yield_kg_ha"] - trial_mean_s
#     trials_df2["yield_gap"].describe().round(0)

#     product_mean_res_s = trials_df2.groupby("product_brand")[
#         "yield_gap"
#     ].transform("mean")
#     # This is the residual of a residual:
#     # a product can have a mean residual -30 kg/ha. This is the difference between the residual on
#     # a given trial and the mean residual of the product. So if in a trial the product is -50 kg/ha
#     # the hyb_double_res will be -20 kg/ha
#     trials_df2["hyb_double_res"] = trials_df2["yield_gap"] - product_mean_res_s
#     return trials_df2


def add_residuals(trials_df3):
    # --------------------------------------------------------------
    # Recalculate EI and Residuals
    # yield_gap: the difference in yield with respect to the trial EI
    trials_df3["ei_kg_ha"] = trials_df3.groupby("id_trial")["yield_kg_ha"].transform(
        "mean"
    )
    trials_df3["yield_gap"] = trials_df3["yield_kg_ha"] - trials_df3["ei_kg_ha"]
    trials_df3["yield_rel"] = trials_df3["yield_kg_ha"] / trials_df3["ei_kg_ha"]
    trials_df3["yield_loss"] = trials_df3["yield_kg_ha"] - trials_df3.groupby(
        "id_trial"
    )["yield_kg_ha"].transform("max")

    # hyb_double_res: is the residual of a residual:This is the difference between the residual on
    # a given trial and the mean residual of the product.
    # A product can have a mean EI residual of -30 kg/ha.  So if in a trial the product is -50 kg/ha
    # the hyb_double_res will be -20 kg/ha
    mean_product_ei_res_s = trials_df3.groupby("product_brand")["yield_gap"].transform(
        "mean"
    )
    trials_df3["hyb_double_res"] = trials_df3["yield_gap"] - mean_product_ei_res_s

    mean_product_ei_res_s = trials_df3.groupby("product_brand")["yield_rel"].transform(
        "mean"
    )
    trials_df3["hyb_double_res_rel"] = trials_df3["yield_rel"] - mean_product_ei_res_s

    return trials_df3


def mark_outliers_trial_rel(trials_df3, crop, sub_dir, limits_rule=[-70, 70]):
    # trial_mean_s = trials_df3.groupby("id_trial")["yield_kg_ha"].transform("mean")
    # trials_df3["yield_gap"] = trials_df3["yield_kg_ha"] - trial_mean_s
    # trials_df3["yield_gap"].describe().round(0)

    # Calculate 25% and 75% quantiles
    q25 = trials_df3["yield_rel"].quantile(0.25).round(1)
    q75 = trials_df3["yield_rel"].quantile(0.75).round(1)

    abs(trials_df3["yield_rel"]).quantile(0.99)

    g = (
        ggplot(trials_df3, aes(x="yield_rel"))
        + geom_histogram(binwidth=0.05, fill=DAG_GREEN, color="black", alpha=1)
        + labs(
            title="Residuals Distribution (Yield / Trial Mean Yield (EI))",
            x="Relative Residual (kg/kg)",
            y="Count",
        )
        + geom_vline(xintercept=q25, linetype="dashed", color="red")
        + geom_vline(xintercept=q75, linetype="dashed", color="red")
        + annotate(
            "text",
            x=q25,
            y=2,
            label=f"25th Percentile = {q25:.2f}",
            # color="red",
            angle=90,
            va="bottom",
            ha="right",
        )
        + annotate(
            "text",
            x=q75,
            y=2,
            label=f"75th Percentile = {q75:.2f}",
            # color="red",
            angle=90,
            va="bottom",
            ha="right",
        )
        # + scale_x_continuous(breaks=np.arange(-2500, 2500, 250), limits=[-2500, 2500])
        # + xlim(-90, 90)
        + theme_ff()
        + theme(
            figure_size=(10, 6),
            axis_title=element_text(size=14),
            axis_text=element_text(size=10),
            title=element_text(size=16),
        )
    )
    display(g)
    g.save(
        f"/home/mandrini/repositories/seed_rec_revision_v2/data_work/figures/{crop}/{sub_dir}/residual_hist.png",
        dpi=300,
    )

    # Outliers Fixed Interval------------------------------------------------------------------
    trials_df3["flag_outlier_trial"] = np.where(
        trials_df3["yield_rel"].between(limits_rule[0], limits_rule[1]),
        0,
        1,
    )

    # ------------------------------------------------------------------

    trial_means = (
        trials_df3.groupby("id_trial")["yield_kg_ha"]
        .mean()
        .reset_index()
        .sort_values(by="yield_kg_ha")
    )
    trial_means["ordered_trial"] = range(1, len(trial_means) + 1)
    trials_df3.drop("ordered_trial", axis=1, errors="ignore", inplace=True)
    trials_df3 = trials_df3.merge(
        trial_means[["id_trial", "ordered_trial"]], on="id_trial"
    )

    g = (
        ggplot(
            trials_df3,
            aes(x="ordered_trial", y="yield_kg_ha", color="factor(flag_outlier_trial)"),
        )
        + geom_point(size=1)
        + scale_color_manual(values=colors_dict, labels=labels_dict)
        + labs(
            x="Trial (Ordered by Mean Yield)",
            y="Yield (kg/ha)",
            color="Outlier Status",
            title="First Pass: Trial Outliers",
        )
        + theme_ff()
        + theme(
            legend_position=(0.9, 0.1),  # Legend position
            axis_text_x=element_text(rotation=90, hjust=1),
            figure_size=(10, 6),
            # axis_title=element_text(size=14),
            # axis_text=element_text(size=10),
            # title=element_text(size=16),
        )
    )

    display(g)
    g.save(
        f"/home/mandrini/repositories/seed_rec_revision_v2/data_work/figures/{crop}/{sub_dir}/outlier_trial.png",
        dpi=300,
    )
    return trials_df3


# --------------------------------------------------------------
# Product Level
# --------------------------------------------------------------
def mark_outliers_product_rel(trials_df3, crop, sub_dir, limits_rule=[-50, 50]):
    # product_mean_res_s = trials_df3.groupby("product_brand")[
    #     "yield_gap"
    # ].transform("mean")
    # # This is the residual of a residual:
    # # a product can have a mean residual -30 kg/ha. This is the difference between the residual on
    # # a given trial and the mean residual of the product. So if in a trial the product is -50 kg/ha
    # # the hyb_double_res will be -20 kg/ha
    # trials_df3["hyb_double_res"] = trials_df3["yield_gap"] - product_mean_res_s

    # Outliers Fixed Interval ------------------------------------------------------------------
    trials_df3["flag_outlier_hyb"] = np.where(
        trials_df3["hyb_double_res_rel"].between(limits_rule[0], limits_rule[1]),
        0,
        1,
    )

    trials_df3["hyb_double_res_rel"].describe().round(2)
    # Outliers DBSCAN ------------------------------------------------------------------
    # group = trials_df3.loc[trials_df3["id_trial"] == "Milo_21", "yield_gap"]
    # def mark_outliers_dbscan(group):
    #     # Reshape the data to be 2D
    #     group_reshaped = group.values.reshape(-1, 1)
    #     db = DBSCAN(eps=5, min_samples=2).fit(group_reshaped)
    #     labels = db.labels_

    #     # -1 label is considered as noise by DBSCAN
    #     outliers = labels == -1

    #     # Calculate min and max of non-outliers
    #     non_outlier_values = group[~outliers]
    #     if len(non_outlier_values) == 0:
    #         return outliers  # If all are outliers, return as is

    #     min_non_outlier = non_outlier_values.min()
    #     max_non_outlier = non_outlier_values.max()

    #     # Mark as outliers only if outside the range of min and max non-outlier values
    #     final_outliers = (group < min_non_outlier) | (group > max_non_outlier)
    #     return final_outliers

    # # Apply mark_outliers by group using transform
    # trials_df3["flag_outlier_hyb"] = trials_df3.groupby("product_brand")[
    #     "hyb_double_res"
    # ].transform(mark_outliers_dbscan)
    # ---------------------------------------------------------------------------------

    product_res_means = (
        trials_df3.groupby("product_brand")
        .agg(
            mean=("yield_rel", "mean"),
            sd=("yield_rel", "std"),
            range=(
                "yield_rel",
                lambda x: np.percentile(x, 95) - np.percentile(x, 5),
            ),
            n=("yield_rel", "count"),
        )
        .reset_index()
        .sort_values(by="mean")
    )
    plot_df = product_res_means.loc[product_res_means["n"] > 5].copy()
    if False:
        g = (
            ggplot(
                plot_df,
                aes(x="mean", y="sd"),
            )
            + geom_point(
                size=1,
                color=DAG_GREEN,
            )
            + theme_ff()
            + labs(
                x="Product Mean Yield Residual(kg/ha))",
                y="Residual Standard Deviation (kg/ha)",
                title="Heteroscedasticity Test",
            )
        )
        display(g)
        g.save(
            f"/home/mandrini/repositories/seed_rec_revision_v2/data_work/figures/{crop}/{sub_dir}/heteroscedasticity.png",
            dpi=300,
        )

    product_res_means["ordered_hyb"] = range(1, len(product_res_means) + 1)

    trials_df3.drop("ordered_hyb", axis=1, errors="ignore", inplace=True)
    trials_df3 = trials_df3.merge(
        product_res_means[["product_brand", "ordered_hyb"]], on="product_brand"
    )

    g = (
        ggplot(
            trials_df3,
            aes(x="ordered_hyb", y="yield_rel", color="factor(flag_outlier_hyb)"),
        )
        + geom_point(
            size=1,
            # color=DAG_GREEN,
        )
        + scale_color_manual(values=colors_dict, labels=labels_dict)
        + theme_ff()
        + theme(
            legend_position=(0.9, 0.1),  # Legend position
            axis_text_x=element_text(rotation=90, hjust=1),
            figure_size=(10, 6),
        )
        + labs(
            x="Product (Ordered by Mean Yield Residual)",
            y="Product Residual (kg/ha)",
            color="Outlier Status",
            # title="Yield Data with Outliers Highlighted",
            title="Second Pass: Product Outliers",
        )
    )
    display(g)
    g.save(
        f"/home/mandrini/repositories/seed_rec_revision_v2/data_work/figures/{crop}/{sub_dir}/outlier_products.png",
        dpi=300,
    )
    return trials_df3


# --------------------------------------------------------------
# Trial + Product
# --------------------------------------------------------------
def mark_outliers_final(trials_df3, crop, sub_dir):
    idx_both = (trials_df3["flag_outlier_trial"] == 1) & (
        trials_df3["flag_outlier_hyb"] == 1
    )
    trials_df3["flag_outlier_both"] = np.where(idx_both, 1, 0)

    trials_df3.loc[
        (trials_df3["flag_outlier_trial"] == 1) & (trials_df3["flag_outlier_hyb"] == 0)
    ]
    trials_df3.loc[
        (trials_df3["flag_outlier_trial"] == 0) & (trials_df3["flag_outlier_hyb"] == 1)
    ]

    g = (
        ggplot(
            trials_df3,
            aes(x="ordered_trial", y="yield_kg_ha", color="factor(flag_outlier_both)"),
        )
        + geom_point(size=1)
        + scale_color_manual(values=colors_dict, labels=labels_dict)
        + labs(
            x="Trial (Ordered by Mean Yield)",
            y="Yield (kg/ha)",
            color="Outlier Status",
            # title="Yield Data with Outliers Highlighted",
            title="Final Outliers",
        )
        + theme_ff()
        + theme(
            legend_position=(0.9, 0.1),  # Legend position
            axis_text_x=element_text(rotation=90, hjust=1),
            figure_size=(10, 6),
            # axis_title=element_text(size=14),
            # axis_text=element_text(size=10),
            # title=element_text(size=16),
        )
    )
    display(g)
    g.save(
        f"/home/mandrini/repositories/seed_rec_revision_v2/data_work/figures/{crop}/{sub_dir}/outlier_final.png",
        dpi=300,
    )

    return trials_df3


def fill_flags_na(df):
    """Fills the na valus with zero"""
    df.loc[:, df.columns.str.contains("flag_")] = df.loc[
        :, df.columns.str.contains("flag_")
    ].fillna(0)
    return df


# col1, col2 = "flag_outlier_trial", "flag_outlier_hyb"
def plot_confusion_matrix(trials_df3, crop, sub_dir):
    """
    Plots the confusion matrix of two boolean columns from a DataFrame.

    :param df: pandas DataFrame containing the data
    :param col1: str, name of the first boolean column
    :param col2: str, name of the second boolean column
    :return: plotnine object
    """
    # Compute confusion matrix
    confusion_matrix = pd.crosstab(
        trials_df3["flag_outlier_trial"], trials_df3["flag_outlier_hyb"]
    )

    # Transform the confusion matrix to a long format
    confusion_matrix_long = confusion_matrix.reset_index().melt(
        id_vars="flag_outlier_trial"
    )

    label_df = trials_df3[
        ["flag_outlier_trial", "flag_outlier_hyb", "flag_outlier_both"]
    ].drop_duplicates()
    confusion_matrix_long = pd.merge(confusion_matrix_long, label_df, how="left")
    # Plot confusion matrix
    g = (
        ggplot(
            confusion_matrix_long,
            aes(
                x="flag_outlier_trial",
                y="flag_outlier_hyb",
                fill="factor(flag_outlier_both)",
            ),
        )
        + geom_tile(aes(width=0.95, height=0.95))
        + geom_text(aes(label="value"), color="white", size=10)
        + scale_fill_manual(values=colors_dict, labels=labels_dict)
        # + scale_fill_gradient(low=DAG_GREEN, high=DAG_RED)
        + labs(
            title="Outlier Confusion Matrix",
            x="Is Outlier (Trial)",
            y="Is Outlier (Product)",
            fill="Final Decision",
        )
        + theme(
            figure_size=(6, 3),
            axis_title=element_text(size=12),
            axis_text=element_text(size=10),
            title=element_text(size=14),
        )
    )
    display(g)
    g.save(
        f"/home/mandrini/repositories/seed_rec_revision_v2/data_work/figures/{crop}/{sub_dir}/outlier_confusion_mat.png",
        dpi=300,
    )


def drop_outliers(trials_df2):
    # Drop Outliers, and related columns
    trials_df3 = (
        trials_df2.loc[~trials_df2["flag_outlier_both"]]
        .drop(
            [
                "ordered_trial",
                "ordered_hyb",
                "flag_outlier_hyb",
                "flag_outlier_trial",
                "flag_outlier_both",
                "yield_gap",
                "hyb_double_res",
            ],
            axis=1,
        )
        .copy()
    )

    return trials_df3


def average_repetitions(trials_df3):
    # Average Repetitions in same trial

    cols_grp = list(trials_df3.columns)
    cols_grp.remove("yield_kg_ha")
    cols_grp.remove("moisture")

    trials_df3 = (
        trials_df3.groupby(cols_grp, dropna=False)
        .agg(yield_kg_ha=("yield_kg_ha", "mean"), moisture=("moisture", "mean"))
        .reset_index()
    )
    return trials_df3


def identify_viable_product_soft(trials_df3, gsheet_obj, sheet_id, crop, sub_dir):
    # Get years count per product -----------------------------------------------------
    count_df = (
        trials_df3.groupby(["product_brand", "year"])
        .agg(
            plots_cnt_year=("yield_kg_ha", "count"),
        )
        .reset_index()
    )

    # count_df = count_df.loc[count_df["plots_cnt_year"] > 1].copy()
    years_cnt_df = count_df.groupby(["product_brand"]).agg(
        years_cnt=("year", "nunique")
    )
    # Get Performance per product -----------------------------------------------------
    performance_df = trials_df3.groupby(["product_brand"]).agg(
        yield_gap=("yield_gap", "mean"),
        yield_rel=("yield_rel", "mean"),
    )

    # Get explored EI per product -----------------------------------------------------
    explored_ei_df = (
        trials_df3.drop_duplicates(subset=["id_trial", "product_brand"])
        .groupby(["product_brand"])
        .agg(
            yield_trial_05=("ei_kg_ha", lambda x: np.percentile(x, 5)),
            yield_trial_95=("ei_kg_ha", lambda x: np.percentile(x, 95)),
            ei_range=(
                "ei_kg_ha",
                lambda x: np.percentile(x, 95) - np.percentile(x, 5),
            ),
            trials_cnt_total=("yield_kg_ha", "count"),
        )
        .round(1)
        # .reset_index("brand_name")
    )

    explored_ei_df["yield_trial_05"].describe()
    explored_ei_df["yield_trial_95"].describe()
    explored_ei_df["ei_range"].describe()

    # Merge Everything -----------------------------------------------------
    merge_ls = [explored_ei_df, years_cnt_df, performance_df]
    sum_df = pd.concat(
        merge_ls,
        axis=1,
    ).reset_index()

    # Filter Viable Products -----------------------------------------------------
    if sub_dir == "icpt":
        viable_hyb_df = sum_df.loc[
            (sum_df["trials_cnt_total"] > 20)
            & (sum_df["years_cnt"] >= 2)
            & (sum_df["ei_range"] > 50)
            & ~(sum_df["product_brand"].str.lower().str.contains("exp"))
            & (sum_df["product_brand"].str.split("_").str[0] != "usda")
            # & (sum_df["brand_name"] != "usda")
        ].sort_values("trials_cnt_total", ascending=False)
        range_id = "icpt_viable_products!K1"  # Tab
        clear_range_id = f"{range_id}:S1000"  # Tab
    elif sub_dir == "seed_companies":

        """Identify products seen in very few trials"""

        viable_hyb_df = sum_df.loc[
            (sum_df["trials_cnt_total"] > 10)
            & (sum_df["years_cnt"] >= 2)
            & (sum_df["ei_range"] > 30)
            & ~(sum_df["product_brand"].str.lower().str.contains("exp"))
        ].sort_values("trials_cnt_total", ascending=False)
        range_id = "sc_viable_products!K1"  # Tab
        clear_range_id = f"{range_id}:S1000"  # Tab

    print(f"There are {len(viable_hyb_df)} viable products")

    response = pd_to_gsheets(
        viable_hyb_df,
        gsheet_obj,
        sheet_id,
        range_id,
        clear_sheet=True,
        clear_range_id=clear_range_id,
        chunk_size=3000,
        verbose=True,
    )

    viable_hyb_df = viable_hyb_df[["product_brand"]].drop_duplicates()

    trials_df3.reset_index(drop=True, inplace=True)
    merged_df = trials_df3.merge(
        viable_hyb_df[["product_brand"]],
        on=["product_brand"],
        how="left",
        indicator=True,
    )

    trials_df3["viable_product"] = merged_df["_merge"] == "both"

    # idx_viable = trials_df3["product_brand"].isin(
    #     viable_hyb_df["product_brand"].unique()
    # )

    # trials_df3["viable_product"] = np.where(idx_viable, True, False)

    assert (
        trials_df3.loc[trials_df3["viable_product"], "rm"].isna().sum() == 0
    ), "Missing RM for some viable products"

    if False:  # Explore
        trials_df3.loc[idx_viable & (trials_df3["rm"].isna())].groupby(
            ["product_brand"]
        ).agg(n=("id_trial", "count")).sort_values(
            by="n", ascending=False
        ).reset_index()
        trials_df3.loc[idx_viable & (trials_df3["rm"].isna())]
        trials_df3.loc[trials_df4["product_brand"] == "21422"]
        # Save Excel File for RM search
        cols_exp = [
            "product",
            "product_brand",
            "pack",
            "rm",
        ]
        trials_df3.loc[
            idx_viable & (trials_df3["rm"].isna()), cols_exp
        ].drop_duplicates().to_excel(
            f"/home/mandrini/repositories/seed_rec_revision_v2/data_work/data/{crop}/{sub_dir}/processed/trials_4.xlsx"
        )

    return trials_df3


def filter_and_save_datasets(trials_df3, info_locs_gdf2, crop, sub_dir):
    # Remove experimental
    # idx_exp = (
    #     trials_df3["product_brand"]
    #     .str.contains(
    #         "ex|other|choose|test|full|short|mid"
    #     )  # "ex|other|choose|check|test|full|short|mid"
    #     .astype(bool)
    #     .fillna(False)
    # )
    # trials_df3.loc[idx_exp, "product_brand"].value_counts().head(20)
    # trials_df3 = trials_df3[~idx_exp].reset_index(drop=True)

    # Drop missing data
    trials_df3 = trials_df3.replace("nan", np.nan)
    trials_df3 = trials_df3.dropna(subset=["yield_kg_ha", "product", "brand_name"])

    # Remove low count products
    product_reps_cnt = trials_df3.groupby(["product_clean"])["yield_kg_ha"].transform(
        "count"
    )
    trials_df3 = trials_df3[product_reps_cnt >= 10].copy()

    # Remove few years products
    product_year_cnt = trials_df3.groupby(["product_clean"])["year"].transform(
        "nunique"
    )
    trials_df3 = trials_df3[product_year_cnt > 1].copy()

    # Save the locs that have some product
    info_locs_gdf3 = info_locs_gdf2.loc[
        info_locs_gdf2["id_loc"].isin(
            # trials_df3.loc[trials_df3["viable_product"], "id_loc"].unique()
            trials_df3.loc[:, "id_loc"].unique()
        )
    ].copy()

    # Save a new version of the trial data with the viable column

    trials_df3.to_parquet(
        f"/home/mandrini/repositories/seed_rec_revision_v2/data_work/data/{crop}/{sub_dir}/processed/trials_3.parquet",
    )

    info_locs_gdf3.to_file(
        f"/home/mandrini/repositories/seed_rec_revision_v2/data_work/data/{crop}/{sub_dir}/processed/info_locs_3.gpkg",
        driver="GPKG",
    )

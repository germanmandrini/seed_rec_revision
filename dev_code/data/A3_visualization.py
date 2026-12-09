import os
import sys
import numpy as np
import pandas as pd
import geopandas as gpd
from plotnine import *
from IPython.display import display
from shapely.geometry import Polygon
sys.path.append("/home/mandrini/repositories/ds_utils/") 

from utils import *

pd.set_option("display.max_rows", 20)

sys.path.append("/home/mandrini/repositories/")

from dagtools.dagtools.utils.plotting import *
from dagtools.dagtools.utils.gsheets import *
from dagtools.dagtools.boundaries.boundaries import *
sys.path.insert(0, "/home/mandrini/repositories/seed_rec_revision_v2")
from dev_code.seeds_utils import get_gdm_regions, load_technologies
from dev_code.data.nosheets import get_gsheets_connector, pd_to_gsheets


# ---------------------------------------------------------------------------------------------------------------
# D4 Visualizations
# ---------------------------------------------------------------------------------------------------------------


# --------------------------------------------------------------
# Yield by Year
# --------------------------------------------------------------
def summarize_trials(df):
    yields_year_df = (
        df.groupby(["year", "id_trial"])["yield_kg_ha"].mean().reset_index()
    )
    product_year = (
        df.groupby("year").agg(product_unique=("product", "nunique")).reset_index()
    )

    year_sum_df = (
        yields_year_df.groupby("year")
        .agg(
            yield_min=("yield_kg_ha", "min"),
            yield_mean=("yield_kg_ha", "mean"),
            yield_max=("yield_kg_ha", "max"),
            trials_cnt=("id_trial", "nunique"),
        )
        .reset_index()
    )
    cols_round = ["yield_min", "yield_mean", "yield_max"]
    year_sum_df[cols_round] = year_sum_df[cols_round].astype(float).round(1)

    year_sum_df = pd.merge(year_sum_df, product_year)
    return year_sum_df


def plot_yield_by_year(trials_df3, gsheet_obj, sheet_id, sub_dir, crop):
    load_df = pd.read_parquet(
        f"/depot/ciampitti/data/mandrini/yield_scraping/gdm/{crop}/trials.parquet"
    )
    sum_initial_df = summarize_trials(load_df)

    sum_final_df = summarize_trials(trials_df3)

    year_sum_df = pd.merge(
        sum_final_df,
        sum_initial_df[["year", "trials_cnt", "product_unique"]],
        on="year",
        suffixes=("_final", "_initial"),
    )
    # Reorder columns: first those without '_initial' or '_final', then '_initial', then '_final'
    cols = year_sum_df.columns.tolist()
    base_cols = [
        c for c in cols if not c.endswith("_initial") and not c.endswith("_final")
    ]
    initial_cols = [c for c in cols if c.endswith("_initial")]
    final_cols = [c for c in cols if c.endswith("_final")]
    year_sum_df = year_sum_df[base_cols + initial_cols + final_cols]
    display(year_sum_df)

    range_id = f"visualize!A16"  # Tab
    clear_range_id = f"{range_id}:F22"

    response = pd_to_gsheets(
        year_sum_df,
        gsheet_obj,
        sheet_id,
        range_id,
        clear_sheet=True,
        clear_range_id=clear_range_id,
        chunk_size=3000,
        verbose=True,
    )

    trials_df3.groupby("year")["yield_kg_ha"].describe().round(1)
    trials_df3["year"] = trials_df3["year"].astype(int).astype(str)
    y_lim_max = year_sum_df["yield_max"].max()

    x_lims = list(trials_df3["year"].unique())
    x_lims.sort(key=float)

    g = (
        ggplot(data=trials_df3)
        + geom_boxplot(
            aes(
                x="year",
                y="yield_kg_ha",
                group="year",
            ),
            color=DAG_GREEN,
            # width=2,
            outlier_size=0.5,
            # position=position_dodge(1),
            # outlier_shape="",
        )
        + ylim(0, y_lim_max)
        + labs(
            x="",
            y="Yield (kg/ha)",
            # color="",
            title="Yield Distribution by Year",
        )
        + scale_x_discrete(limits=x_lims)
        + theme_ff()
        + theme(
            figure_size=[6, 3],
        )
    )
    display(g)
    g.save(
        f"/home/mandrini/repositories/seed_rec_revision_v2/data_work/figures/{crop}/{sub_dir}/yield_by_year.png",
        dpi=300,
    )


# --------------------------------------------------------------
# Boxplot Source
# --------------------------------------------------------------
def plot_yield_by_source(trials_df3, gsheet_obj, sheet_id, sub_dir, crop):

    plot_df = trials_df3.loc[trials_df3["state_abbv"] == "IA"].copy()
    plot_df["year"].value_counts()

    plot_df.loc[plot_df["year"] == "2024"].groupby(["source_name", "year"])[
        "yield_kg_ha"
    ].describe()

    source_sum_df = (
        plot_df.groupby(["source_name", "year"])
        .agg(
            # yield_min=("yield_kg_ha", "min"),
            yield_mean=("yield_kg_ha", "mean"),
            # yield_max=("yield_kg_ha", "max"),
            trials_cnt=("id_trial", "nunique"),
        )
        .round(0)
        .reset_index()
    )

    range_id = f"visualize!A56"  # Tab
    clear_range_id = f"{range_id}:E80"

    response = pd_to_gsheets(
        source_sum_df,
        gsheet_obj,
        sheet_id,
        range_id,
        clear_sheet=True,
        clear_range_id=clear_range_id,
        chunk_size=3000,
        verbose=True,
    )

    y_lim_max = plot_df["yield_kg_ha"].max()
    # x_lims = list(trials_df3["year"].unique())
    # x_lims.sort(key=float)

    g = (
        ggplot(data=plot_df)
        + geom_boxplot(
            aes(
                x="source_name",
                y="yield_kg_ha",
                group="source_name",
            ),
            color=DAG_GREEN,
            # width=2,
            outlier_size=0.5,
            # position=position_dodge(1),
            # outlier_shape="",
        )
        + ylim(0, y_lim_max)
        + labs(
            x="",
            y="Yield (kg/ha)",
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
    g.save(
        f"/home/mandrini/repositories/seed_rec_revision_v2/data_work/figures/{crop}/{sub_dir}/yield_by_source.png",
        dpi=300,
    )


# --------------------------------------------------------------
# Maps
# --------------------------------------------------------------
def plot_trial_map_rm_zones(info_locs_gdf3, trials_df3, sub_dir, crop):
    # Load spatial data
    # counties = get_us_counties(coterminous=True).to_crs("epsg:5070")
    # counties["geometry"] = counties["geometry"].simplify(1000)
    states_gdf = (
        get_us_states(coterminous=True)
        .to_crs("epsg:5070")
        .rename({"name_abbv": "state_abbv"}, axis=1)
    )
    lakes_gdf = get_great_lakes(coterminous=True).to_crs("epsg:5070")
    file_dict = {"corn": "rm_zones4", "soybeans": "rm_zones2"}
    rm_gdf = gpd.read_file(
        f"/depot/ciampitti/data/mandrini/hybrids_rec_tool/data/{crop}/{file_dict[crop]}.gpkg"
    ).to_crs("EPSG:5070")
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
    states_sum = (
        info_locs_gdf3.groupby(["state_abbv"])
        .agg(count=("id_trial", "count"))
        .reset_index()
    )

    states_sum = states_sum.loc[states_sum["count"] > 10].copy()
    states_sel = states_gdf.loc[states_gdf["state_abbv"].isin(states_sum["state_abbv"])]
    # Add EI ----------------------------------------------
    ei_df = trials_df3[["id_trial", "ei_kg_ha"]].drop_duplicates()
    locs_year_gdf = pd.merge(info_locs_gdf3, ei_df, on="id_trial", how="left")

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

    rm_roi = rm_gdf.clip(roi_gdf)
    rm_roi = rm_roi.loc[rm_roi["geometry"].area.round(1) / 1e10 > 0.2]

    locs_year_gdf["geometry"] = locs_year_gdf["geometry"].centroid
    # Add coordinates in 5070
    locs_year_gdf["lat"] = locs_year_gdf["geometry"].y
    locs_year_gdf["lon"] = locs_year_gdf["geometry"].x
    base_size = 11
    half_line = 1
    # One Map with locs per year---------------------
    g = (
        ggplot()
        + geom_map(rm_roi, aes(fill="rm_zone"), alpha=0.4, color=None)
        + geom_map(states_roi, fill=None, color="black", size=0.3)
        + geom_point(
            locs_year_gdf,
            aes(x="lon", y="lat"),
            color="black",
            alpha=1,
            # shape="o",
            size=0.01,
            # show_legend={"alpha": False},
        )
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
        + scale_fill_manual(values=DAG_palette)
        + labs(
            title="Trials Distribution",
            fill="RM Zone",
            size="Mean Yield (kg/ha)",
            x="",
            y="",
        )
        + theme_void()
        + guides(
            fill=guide_legend(title="RM Zone", nrow=2, order=1),
            size=guide_legend(title="Mean Yield (kg/ha)", nrow=2, order=2),
        )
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
        f"/home/mandrini/repositories/seed_rec_revision_v2/data_work/figures/{crop}/{sub_dir}/trials_rm_map.png",
        dpi=300,
    )

    g2 = g + facet_wrap("~year", nrow=2)
    display(g2)

    g2.save(
        f"/home/mandrini/repositories/seed_rec_revision_v2/data_work/figures/{crop}/{sub_dir}/trials_rm_map_year.png",
        dpi=300,
    )


def plot_trial_map_gdm_regions(info_locs_gdf3, sub_dir, crop):
    # Load spatial data

    states_gdf = (
        get_us_states(coterminous=True)
        .to_crs("epsg:5070")
        .rename({"name_abbv": "state_abbv"}, axis=1)
    )
    lakes_gdf = get_great_lakes(coterminous=True).to_crs("epsg:5070")
    gdm_gdf = get_gdm_regions()

    states_sum = (
        info_locs_gdf3.groupby(["state_abbv"])
        .agg(count=("id_trial", "count"))
        .reset_index()
    )

    states_ls = states_sum.loc[states_sum["count"] > 10, "state_abbv"].tolist()
    states_ls = set(states_ls+["FL", "TX"]) #Add florida and texas so it looks better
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

    # rm_roi = rm_gdf.clip(roi_gdf)
    # rm_roi = rm_roi.loc[rm_roi["geometry"].area.round(1) / 1e10 > 0.2]

    locs_year_gdf = info_locs_gdf3.copy()
    locs_year_gdf["geometry"] = locs_year_gdf["geometry"].centroid
    # Add coordinates in 5070
    locs_year_gdf["lat"] = locs_year_gdf["geometry"].y
    locs_year_gdf["lon"] = locs_year_gdf["geometry"].x
    base_size = 11
    half_line = 1
    DAG_palette = [
                "#0072B2",  # blue
                "#E69F00",  # orange
                "#009E73",  # green
                "#CC79A7",  # purple
                "#D55E00",  # vermillion
                "#56B4E9",  # sky blue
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
            aes(x="lon", y="lat"),
            color="black",
            alpha=1,
            # shape="o",
            size=0.01,
            # show_legend={"alpha": False},
        )
        # + geom_map(lakes_roi, fill="lightgrey")
        + coord_fixed()
        + scale_fill_manual(values=DAG_palette)
        + labs(
            # title="Trials Distribution",
            fill="",
            size="Mean Yield (kg/ha)",
            x="",
            y="",
        )
        + theme_void()
        + guides(
            fill=guide_legend(nrow=3, order=1),
        )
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
                margin={"b": 3},
            ),
            # legend_title=element_text(
            #     margin={"r": 20},
            # ),
            legend_text=element_text(size=8),  # smaller font
            legend_box_spacing=0.0001,  # ↓ reduce space between plot and legend
        )
        
    )
    display(g)

    g.save(
        f"/home/mandrini/repositories/seed_rec_revision_v2/data_work/figures/{crop}/{sub_dir}/trials_gdm_regions_map.png",
        dpi=300,
    )

    g.save(
        f"/home/mandrini/repositories/seed_rec_revision_v2/data_work/figures/{crop}/{sub_dir}/trials_gdm_regions_map.pdf",
        dpi=300,
    )

    g2 = g + facet_wrap("~year", nrow=2)
    display(g2)

    g2.save(
        f"/home/mandrini/repositories/seed_rec_revision_v2/data_work/figures/{crop}/{sub_dir}/trials_gdm_regions_map_year.png",
        dpi=300,
    )

    g2.save(
        f"/home/mandrini/repositories/seed_rec_revision_v2/data_work/figures/{crop}/{sub_dir}/trials_gdm_regions_map_year.pdf",
        dpi=300,
    )


# --------------------------------------------------------------
# Technology Pack
# --------------------------------------------------------------
def plot_technology_pack(trials_df3, gsheet_obj, sheet_id, crop):
    trials_df3.groupby("pack")["yield_kg_ha"].mean().sort_values(ascending=False)

    pack_df = (
        trials_df3.groupby("pack")
        .agg(
            yield_gap=("yield_gap", "mean"),
            cnt=("yield_gap", "count"),
        )
        .sort_values("yield_gap", ascending=False)
        .round(2)
        .reset_index()
    )
    pack_df = pack_df.loc[pack_df["cnt"] > 5].copy()
    pack_df.loc[pack_df["pack"] == "", "pack"] = "(empty)"

    technologies_dict = load_technologies(crop)
    # Add a new column named "description" using the map function
    pack_df["description"] = pack_df["pack"].map(technologies_dict)

    range_id = f"visualize!M16"  # Tab
    clear_range_id = f"{range_id}:R21"

    response = pd_to_gsheets(
        pack_df,
        gsheet_obj,
        sheet_id,
        range_id,
        clear_sheet=True,
        clear_range_id=clear_range_id,
        chunk_size=3000,
        verbose=True,
    )

    pack_year_df = (
        trials_df3.groupby(["pack", "year"])
        .agg(
            yield_gap=("yield_gap", "mean"),
            cnt=("yield_gap", "count"),
        )
        .sort_values("yield_gap", ascending=False)
        .round(2)
        .reset_index()
    )

    # Export yield gap by year --------------------------------------
    pack_year_yield = (
        pd.pivot_table(pack_year_df, columns="year", index="pack", values="yield_gap")
        .round(2)
        .reset_index()
    )

    display(pack_year_yield)

    range_id = f"visualize!M24"  # Tab
    clear_range_id = f"{range_id}:R27"

    response = pd_to_gsheets(
        pack_year_yield,
        gsheet_obj,
        sheet_id,
        range_id,
        clear_sheet=True,
        clear_range_id=clear_range_id,
        chunk_size=3000,
        verbose=True,
    )

    # Export pack proportions by year --------------------------------------
    pack_year_prop = pd.pivot_table(
        pack_year_df, columns="year", index="pack", values="cnt"
    )

    # Divide the dataframe by the sum of each column to get proportions
    pack_year_prop = pack_year_prop / pack_year_prop.sum()

    # Round the proportions to your preferred decimal places
    pack_year_prop = pack_year_prop.round(2).reset_index()

    display(pack_year_prop)

    range_id = f"visualize!M32"  # Tab
    clear_range_id = f"{range_id}:R40"

    response = pd_to_gsheets(
        pack_year_prop,
        gsheet_obj,
        sheet_id,
        range_id,
        clear_sheet=True,
        clear_range_id=clear_range_id,
        chunk_size=3000,
        verbose=True,
    )


def plot_yield_vs_ei(
    trials_df3, sub_dir, crop, ei_limits=None, save_plot=False, label_extreme_locs=False
):

    ei_min, ei_max = ei_limits

    g = (
        ggplot(trials_df3, aes(x="ei_kg_ha", y="yield_kg_ha"))
        + geom_point(size=0.001, color=DAG_YELLOW)  # aes(color="year"),
        + geom_smooth(method="lm", se=False, size=0.8, color=DAG_GREEN)
        + labs(
            title="Yield vs Environmental Index (EI)",
            x="EI (kg/ha)",
            y="Yield (kg/ha)",
        )
        + theme_ff()
        + theme(
            legend_position="none",
            figure_size=(5, 4),
        )
    )
    if ei_limits is not None:
        g = (
            g
            + geom_vline(xintercept=ei_min, linetype="dashed", color="red")
            + geom_vline(xintercept=ei_max, linetype="dashed", color="red")
        )
    if label_extreme_locs:
        labels_df = (
            trials_df3[["id_trial", "ei_kg_ha"]]
            .drop_duplicates()
            .sort_values("ei_kg_ha")
        )
        # Remove last part of the string after the second underscore
        if sub_dir == "icpt":
            labels_df["id_trial"] = labels_df["id_trial"].apply(
                lambda x: "_".join(x.split("_")[:2])
            )
        # Filter first and last row

        if sub_dir == "icpt":
            labels_filt_df = labels_df.iloc[[0, -2, -1]]
            labels_filt_df.iloc[-2, 1] = 280
        elif sub_dir == "seed_companies":
            labels_filt_df = labels_df.iloc[[0, -1]]

        g = g + geom_text(
            data=labels_filt_df,
            mapping=aes(x="ei_kg_ha", y=0, label="id_trial"),
            size=6,
            angle=90,
            va="bottom",
            ha="center",
        )
    display(g)
    if save_plot:
        g.save(
            f"/home/mandrini/repositories/seed_rec_revision_v2/data_work/figures/{crop}/{sub_dir}/plot_yield_vs_ei.png",
            dpi=300,
        )


def plot_shelf_life(
    trials_df3,
    sub_dir,
    crop,
):
    sum_df = (
        trials_df3.groupby("product_brand")
        .agg(
            years_cnt=("year", "nunique"),
            trials_cnt=("id_trial", "nunique"),
        )
        .sort_values("years_cnt", ascending=False)
        .reset_index()
    )
    g = (
        ggplot(sum_df, aes(x="years_cnt"))
        + geom_histogram(binwidth=1, fill=DAG_GREEN, color="black", alpha=1)
        + labs(
            title="Shelf Life",
            x="Years",
            y="Products (Count)",
        )
        + scale_x_continuous(breaks=range(0, sum_df["years_cnt"].max() + 1, 1))
        + theme_ff()
        + theme(
            figure_size=(3, 3),
            # axis_title=element_text(size=14),
            # axis_text=element_text(size=10),
            # title=element_text(size=16),
        )
    )
    display(g)
    g.save(
        f"/home/mandrini/repositories/seed_rec_revision_v2/data_work/figures/{crop}/{sub_dir}/shelf_life.png",
        dpi=300,
    )

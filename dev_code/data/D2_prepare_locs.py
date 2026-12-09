import os
import sys
import numpy as np
import pandas as pd
import geopandas as gpd
from plotnine import *
from IPython.display import display


sys.path.append("/home/mandrini/repositories/")
from dagtools.dagtools.utils.gsheets import *

from ds_utils.utils import *
sys.path.insert(0, "/home/mandrini/repositories/seed_rec_revision_v2")
from dev_code.data.A1_prepare_locs import (
    process_info_locs,
    filter_matching_locations,
    explore_source_by_state,
    fill_planting_dates,
    delete_not_standard_planting_dates,
)
from dev_code.seeds_utils import get_sheet_id
from dev_code.data.nosheets import get_gsheets_connector, pd_to_gsheets

pd.set_option("display.max_columns", 100)
# Set folders
# sub_dir, crop = "article", "corn"
sub_dir, crop = "article", "soybeans"


def load_locations(crop, sub_dir):
    info_locs_df = pd.read_parquet(
        f"/depot/ciampitti/data/mandrini/yield_scraping/gdm/{crop}/info_locs.parquet"
    )

    return info_locs_df


if __name__ == "__main__":
    # Get connector
    gsheet_obj = get_gsheets_connector()
    sheet_id = get_sheet_id(crop)

    info_locs_df = load_locations(crop, sub_dir)

    # --------------------------------------------------------------
    info_locs_gdf1 = process_info_locs(
        info_locs_df, crop, sub_dir, keep_states=None, rm_zone=True
    )
    info_locs_gdf1.loc[info_locs_gdf1["plant_doy"].isna()].reset_index(drop=True)

    explore_source_by_state(info_locs_gdf1)

    if True:  # Explore Irrigate
        irr_df = (
            info_locs_gdf1.groupby("state_abbv")["irrigate"]
            .value_counts()
            .reset_index()
        )
        irr_wide = pd.pivot_table(irr_df, index="state_abbv", columns="irrigate")
        irr_wide.columns = ["irr_na", "irr_no", "irr_yes"]

        irr_wide = (
            irr_wide.sort_values("irr_yes", ascending=False).reset_index().fillna(0)
        )

        irr_wide = set_col_order(
            irr_wide,
            col_order=[
                "state_abbv",
                "irr_yes",
                "irr_no",
                "irr_na",
            ],
        )

        display(irr_wide.head(15))

        range_id = "irrigation_state!A27"  # Tab
        clear_range_id = f"{range_id}:AJ50"  # Tab

        response = pd_to_gsheets(
            irr_wide,
            gsheet_obj,
            sheet_id,
            range_id,
            clear_sheet=True,
            clear_range_id=clear_range_id,
            chunk_size=3000,
            verbose=True,
        )

    info_locs_gdf1 = fill_planting_dates(info_locs_gdf1)

    # info_locs_gdf1 = delete_not_standard_planting_dates(info_locs_gdf1)

    # This will clean out trials in non-ag regions (Outside RM Zones map)
    # or outside the US
    filter_matching_locations(info_locs_gdf1, crop, sub_dir)

import sys
import pandas as pd
import numpy as np
import geopandas as gpd
import matplotlib.pyplot as plt
import seaborn as sns
from plotnine import *
from shapely import Polygon
from IPython.display import display

sys.path.append("/home/mandrini/repositories/")
sys.path.insert(0, "/home/mandrini/repositories/seed_rec_revision_v2")
from dev_code.seeds_utils import get_sheet_id
from dev_code.data.A3_visualization import *
from dev_code.data.nosheets import get_gsheets_connector, pd_to_gsheets

# Set folders
# sub_dir, crop = "article", "corn"
sub_dir, crop = "article", "soybeans"

if __name__ == "__main__":
    # --------------------------------------------------------------
    # Load Data
    # --------------------------------------------------------------
    info_locs_gdf3 = gpd.read_file(
        f"/home/mandrini/repositories/seed_rec_revision_v2/data_work/data/{crop}/{sub_dir}/processed/info_locs_3.gpkg",
        driver="GPKG",
    )
    trials_df3 = pd.read_parquet(
        f"/home/mandrini/repositories/seed_rec_revision_v2/data_work/data/{crop}/{sub_dir}/processed/trials_3.parquet",
    )

    # Get connector
    gsheet_obj = get_gsheets_connector()
    sheet_id = get_sheet_id(crop)

    # --------------------------------------------------------------
    # Call Functions
    # --------------------------------------------------------------
    plot_yield_by_year(trials_df3, gsheet_obj, sheet_id, sub_dir, crop)
    plot_yield_by_source(trials_df3, gsheet_obj, sheet_id, sub_dir, crop)
    plot_trial_map_rm_zones(info_locs_gdf3, trials_df3, sub_dir, crop)
    plot_trial_map_gdm_regions(info_locs_gdf3, trials_df3, sub_dir, crop)
    plot_technology_pack(trials_df3, gsheet_obj, sheet_id, crop)
    plot_shelf_life(trials_df3, sub_dir, crop)

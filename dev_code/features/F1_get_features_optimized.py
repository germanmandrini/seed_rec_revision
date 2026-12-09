import os
import sys
import shutil
import warnings
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
import multiprocessing
from datetime import datetime
from functools import partial
from shapely.geometry import Point
from plotnine import *
import time
import random
from IPython.display import display

#Change to your repository path
sys.path.append("/home/vmangidi/repositories/")
sys.path.append("/home/vmangidi/repositories/dagtools/")

from dagtools import sdapoly
from ds_utils.utils import check_and_make_directory, delete_parquet_files, set_col_order
from dagtools.features.get_weather_prism import get_prism_weather_for_df
from dagtools.features.get_soil_feat import load_ssurgo_features, get_soil_features_query
from dagtools.config import SHARED_DIR

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

sub_dir, crop = "article", "soybeans"

# --- CONFIGURATION PATHS ---
dagtools_feat_path = os.path.join(SHARED_DIR, "features_gm", "weather", "prism_rasters")

# Load files
info_locs_gdf3 = gpd.read_file(
    f"/home/mandrini/repositories/seed_rec_revision_v2/data_work/data/{crop}/{sub_dir}/processed/info_locs_3.gpkg",
)

# ==============================================================================
# 1. OPTIMIZED EXTRACTION FUNCTIONS (Weather & Soil)
# ==============================================================================
if False:
    import os
    import glob

    pattern = os.path.join(dagtools_feat_path, "*")
    subfolders = glob.glob(pattern)
    subfolders

    pattern = os.path.join(dagtools_feat_path, "**", "*.tif")
    all_paths = glob.glob(pattern, recursive=True)
    all_files = [f for f in all_paths if os.path.isfile(f)]
    all_files

    pattern = os.path.join(dagtools_feat_path, "**", "*tmean*.tif")
    all_paths = glob.glob(pattern, recursive=True)
    files_variable = [f for f in all_paths if os.path.isfile(f)]
    files_variable


# variable, year, month, = "tmean", 2025, 1
variables = ["tmean", "tmin", "tmax", "ppt", "vpdmin", "vpdmax"]

# def get_prism_weather_all_locs(
#     sites_df,
#     dest_dir,
# ):
#     """Optimized: Reads rasters ONCE per month and vectorizes extraction."""
#     variables = ["tmean", "tmin", "tmax", "ppt", "vpdmin", "vpdmax"]

#     unique_locs = (
#         sites_df[["id_loc", "lat", "lon"]].drop_duplicates().reset_index(drop=True)
#     )
#     lats = unique_locs["lat"].values
#     lons = unique_locs["lon"].values
#     ids = unique_locs["id_loc"].values

#     now = datetime.now()
#     current_year = now.year
#     current_month = now.month

#     results = []
#     print(f"  [Weather] Extraction started for {len(unique_locs)} unique locations...")

#     for variable in variables:

#         for year in range(2020, current_year + 1):
#             for month in range(1, 13):
#                 if year == current_year and month >= current_month:
#                     break

#                 date_str = f"{year}{month:02d}"
#                 print(f"  [Weather] Processing {variable}-{date_str}...")

#                 # Search for file
#                 target_file = f"prism_{variable}_us_25m_{date_str}.tif"
#                 target_file_full = os.path.join(dagtools_feat_path, str(year), target_file)

#                 if not os.path.exists(target_file_full):
#                     continue

#                 try:
#                     # src = rasterio.open(found_file)
#                     with rasterio.open(target_file_full) as src:
#                         raster_data = src.read(1)
#                         h, w = raster_data.shape
#                         # Vectorized index lookup
#                         indices = [src.index(lon, lat) for lon, lat in zip(lons, lats)]

#                         month_data = []
#                         i = 50
#                         row, col = indices[i]
#                         for i, (row, col) in enumerate(indices):
#                             if 0 <= row < h and 0 <= col < w:
#                                 month_data.append(
#                                     {
#                                         "id_loc": ids[i],
#                                         "variable": variable,
#                                         "year": year,
#                                         "month": month,
#                                         "value": raster_data[row, col],
#                                     }
#                                 )
#                         results.extend(month_data)
#                 except Exception as e:
#                     print(f"Error reading {target_file_full}: {e}")

#     weather_df = pd.DataFrame(results)
#     if not weather_df.empty:
#         weather_df["variable"] = weather_df["variable"].replace("ppt", "prcp")
#     return weather_df


# weather_merged_df = w_merged.loc[w_merged["id_loc"] == "38.9764_-93.7716"].copy()
def process_weather_stages(weather_merged_df):
    """Calculates crop stages (M0..M4) and pivots to wide format."""
    print("  [Weather] Calculating crop stages and pivoting...")
    weather_merged_df["month_diff"] = (
        weather_merged_df["month"] - weather_merged_df["plant_moy"]
    )
    mask = (weather_merged_df["month_diff"] >= 0) & (
        weather_merged_df["month_diff"] <= 4
    )
    df_filtered = weather_merged_df[mask].copy()

    df_filtered["crop_stage"] = "M" + df_filtered["month_diff"].astype(int).astype(str)

    df_pivot = df_filtered.pivot_table(
        index=["id_loc", "plant_moy", "year"],
        columns=["variable", "crop_stage"],
        values="value",
    )
    df_pivot.columns = [f"{v}_{s}" for v, s in df_pivot.columns]
    return df_pivot.reset_index()


# def load_ssurgo_features():
#     path = "/home/mandrini/repositories/seed_rec_revision_v2/data_work/data/ssurgo/processed/ssurgo_features.parquet"
#     if os.path.exists(path):
#         return pd.read_parquet(path)
#     return pd.DataFrame()





# def get_soil_features_query(geometry, ssurgo_df):
#     """Uses sdapoly to find soil map unit and merges features."""
#     try:
#         loc_gdf = gpd.GeoDataFrame({"geometry": [geometry]}, crs="EPSG:4326")
#         soils_gdf = sdapoly.gdf(loc_gdf)  # Call custom library

#         if soils_gdf.empty:
#             return pd.Series(dtype="float64")

#         soils_gdf["mukey"] = soils_gdf["mukey"].astype(int)
#         soils_gdf["geometry"] = soils_gdf["geometry"].buffer(0)
#         soils_gdf["area_m2"] = soils_gdf["geometry"].to_crs(epsg=5070).area
#         soils_gdf = soils_gdf.sort_values("area_m2", ascending=False).reset_index(
#             drop=True
#         )
#         # myaoi.plot()
#         # ggplot(soils_gdf) + geom_map(aes(fill="factor(mukey)"))
#         # soils_gdf.drop(["geom", "geometry"], axis=1)  # Check it out

#         # Get the largest soil, but if it is missing, it returns a following one
#         for i in range(len(soils_gdf)):
#             mukey = soils_gdf["mukey"][i]
#             feat = ssurgo_df.loc[ssurgo_df["mukey"] == mukey]
#             if not feat.empty:
#                 return feat.iloc[0]
#         return pd.Series(dtype="float64")
#     except:
#         return pd.Series(dtype="float64")


def init_worker(df):
    """
    This runs once per worker process when the pool starts.
    It saves the dataframe to the worker's global memory.
    """
    global shared_ssurgo_df
    shared_ssurgo_df = df


def process_soil_wrapper(args_tup):
    id_loc, geometry = args_tup

    # Configuration
    MAX_RETRIES = 5
    BASE_WAIT = 2  # Initial wait
    for attempt in range(MAX_RETRIES):
        try:
            # 1. Add small jitter BEFORE request to desynchronize parallel workers
            time.sleep(random.uniform(0.5, 1.5))

            # 2. Attempt the query
            # Use the global variable 'shared_ssurgo_df' set by init_worker
            res = get_soil_features_query(shared_ssurgo_df,geometry=geometry,return_series=True,)

            # 3. Handle Empty Result (Valid, just no data)
            if res.empty:
                print(f"No data found for {id_loc}")
                return None

            # 4. Success! Return data
            d = res.to_dict()
            d["id_loc"] = id_loc
            return d

        except Exception as e:
            # 5. FAILURE - Calculate Sleep Time
            # Exponential Backoff: 2s -> 4s -> 8s -> 16s...
            # + Random Jitter (0-2s) to prevent "thundering herd"
            wait_time = (BASE_WAIT ** (attempt + 1)) + random.uniform(0, 2)

            print(
                f"  [Retry {attempt + 1}/{MAX_RETRIES}] Error for {id_loc}: {e}. Sleeping {wait_time:.1f}s..."
            )
            time.sleep(wait_time)

    # 6. FINAL FAILURE (After all retries)
    print(f"  [FAILED] Dropping {id_loc} after {MAX_RETRIES} attempts.")
    return None


# ==============================================================================
# 2. COMBINED EXTRACTION & CLEANING FUNCTION
# ==============================================================================
def get_ran_batches(soil_path_raw, unique_geoms):
    # 1. Identify Already Processed Batches
    processed_ids = set()
    existing_batches = [f for f in os.listdir(soil_path_raw) if f.endswith(".parquet")]
    if existing_batches:
        print(
            f"    Found {len(existing_batches)} existing batch files. Loading processed IDs..."
        )
        for f in existing_batches:
            try:
                # Just read ID column to be fast
                df_batch = pd.read_parquet(
                    os.path.join(soil_path_raw, f), columns=["id_loc", "nccpi3corn"]
                ).dropna()
                processed_ids.update(df_batch["id_loc"].values)
            except Exception as e:
                print(f"    [Warning] Failed to read batch {f}: {e}")
    return processed_ids


def generate_and_save_features(info_locs_gdf3, sub_dir, crop):
    """
    Extracts weather and soil features, cleans them in memory,
    and saves ONLY the final versions to the target folder.
    """
    print(f"\n=== GENERATING CLEAN FEATURES FOR: {crop} ({sub_dir}) ===")

    # 1. Define ALL Directories and create them upfront
    dest_dir = f"/home/mandrini/repositories/seed_rec_revision_v2/data_work/tmp/{crop}/{sub_dir}"
    raw_dir = os.path.join(dest_dir, "raw")
    soil_batches_dir = os.path.join(raw_dir, "soil_batches")

    check_and_make_directory(dest_dir)
    check_and_make_directory(raw_dir)
    check_and_make_directory(soil_batches_dir)

    # 2. Define ALL File Paths
    weather_path_raw = os.path.join(raw_dir, "weather_long.parquet")
    weather_path_final = os.path.join(dest_dir, "weather.parquet")
    soil_path_final = os.path.join(dest_dir, "soil.parquet")

    # 3. Prepare Data
    print("  Preparing Site Data...")
    sites_df = (
        info_locs_gdf3[["id_loc", "plant_moy", "year", "geometry"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    if sites_df.crs != "EPSG:4326":
        sites_df = sites_df.to_crs("EPSG:4326")
    sites_df["lon"] = sites_df.geometry.centroid.x
    sites_df["lat"] = sites_df.geometry.centroid.y

    # --- A. WEATHER ---
    print("\n--- Phase A: Weather (Extract -> Clean -> Save) ---")

    if os.path.exists(weather_path_raw):
        w_long = pd.read_parquet(weather_path_raw)
        processed_weather_ids = w_long["id_loc"].unique()
    else:
        w_long = pd.DataFrame()
        processed_weather_ids = []

    pending_sites_df = sites_df[~sites_df["id_loc"].isin(processed_weather_ids)].copy()
    
    weather_updated = False

    print(f"  Total Locations: {len(sites_df['id_loc'].unique())}")
    print(f"  Already Processed: {len(processed_weather_ids)}")
    print(f"  Remaining to Process: {len(pending_sites_df['id_loc'].unique())}")

    if not pending_sites_df.empty:
        locs = pending_sites_df[["id_loc", "lat", "lon"]].drop_duplicates()
        w_long_new = get_prism_weather_for_df(locs, variables, start_year=2020)

        if not w_long_new.empty:
            w_long_new = w_long_new.drop(columns=["lat", "lon"], errors="ignore")
            w_long_new = w_long_new.dropna(subset=["value"])
            w_long = pd.concat([w_long, w_long_new], ignore_index=True)
            w_long.to_parquet(weather_path_raw)
            print(f"    Saved updated raw weather data to: {weather_path_raw}")
            weather_updated = True

    if weather_updated or not os.path.exists(weather_path_final):
        if not w_long.empty:
            print("    Cleaning and pivoting weather data...")
            w_keys = sites_df[["id_loc", "year", "plant_moy"]].drop_duplicates()
            w_merged = w_long.merge(w_keys, on=["id_loc", "year"], how="inner")
            weather_df = process_weather_stages(w_merged)

            # Clean (Drop High-NaN Columns)
            tol_nan = len(weather_df) * 0.3
            cols_missing = weather_df.columns[
                weather_df.isna().sum() > tol_nan
            ].tolist()
            if cols_missing:
                print(f"    Dropping high-NaN columns: {cols_missing}")
                weather_df.drop(columns=cols_missing, inplace=True)

            weather_df.drop_duplicates(inplace=True)

            # Save
            weather_df.to_parquet(weather_path_final)
            print(f"    Saved final weather data: {weather_path_final}")
        else:
            print("    [Error] No weather data found to clean.")
    else:
        print(f"  Final weather file is up to date: {weather_path_final}")

    # --- B. SOIL ---
    BATCH_SIZE = 100  # Number of locations per batch

    if not os.path.exists(soil_path_final):
        print("\n--- Phase B: Soil (Extract -> Clean -> Save) ---")
        ssurgo_df = load_ssurgo_features()

        if not ssurgo_df.empty:
            unique_geoms = sites_df[["id_loc", "geometry"]].drop_duplicates()

            # 2. Filter Pending Tasks using the clean directory
            processed_ids = get_ran_batches(soil_batches_dir, unique_geoms)
            pending_geoms = unique_geoms[~unique_geoms["id_loc"].isin(processed_ids)]
            tasks_all = [
                (r["id_loc"], r["geometry"]) for _, r in pending_geoms.iterrows()
            ]

            print(f"Total Locations: {len(unique_geoms)}")
            print(f"Already Processed: {len(processed_ids)}")
            print(f"Remaining to Process: {len(tasks_all)}")

            # 3. Process in Batches
            if len(tasks_all) > 0:
                total_batches = int(np.ceil(len(tasks_all) / BATCH_SIZE))

                # i = 0
                for i in range(total_batches):
                    start_idx = i * BATCH_SIZE
                    end_idx = start_idx + BATCH_SIZE
                    batch_tasks = tasks_all[start_idx:end_idx]

                    # Create a unique filename for this batch
                    # We use a timestamp to avoid overwriting if run multiple times
                    batch_filename = (
                        f"batch_{datetime.now().strftime('%Y%m%d%H%M%S')}_{i}.parquet"
                    )
                    batch_path = os.path.join(soil_batches_dir, batch_filename)

                    print(
                        f"Processing Batch {i+1}/{total_batches} ({len(batch_tasks)} locs)..."
                    )

                    if False:
                        # Initialize the global variable for the main process
                        init_worker(ssurgo_df)

                        res_ls = []

                        if False:
                            args_tup = batch_tasks[0]
                            # Find the specific tuple in the list
                            target_id = "40.83421_-87.0037"
                            args_tup = next(
                                task for task in batch_tasks if task[0] == target_id
                            )

                        for args_tup in batch_tasks:
                            res = process_soil_wrapper(args_tup)
                            res_ls.append(res)
                        res_ls = [r for r in res_ls if r is not None]
                        soil_batch_df = pd.DataFrame(res_ls)

                    else:
                        total_cores = os.cpu_count() or 1
                        num_processes = max(1, total_cores - 2)
                        with multiprocessing.Pool(
                            processes=num_processes, initializer=init_worker, initargs=(ssurgo_df,)
                        ) as pool:
                            res_ls = pool.map(process_soil_wrapper, batch_tasks)
                        res_ls = [r for r in res_ls if r is not None]
                        soil_batch_df = pd.DataFrame(res_ls)
                    soil_batch_df.to_parquet(batch_path)

            # 4. Consolidate All Batches
            print("    Consolidating all soil batches...")
            all_batch_files = [
                os.path.join(soil_batches_dir, f)
                for f in os.listdir(soil_batches_dir)
                if f.endswith(".parquet")
            ]

            if all_batch_files:
                soil_df = pd.concat(
                    [pd.read_parquet(f) for f in all_batch_files], ignore_index=True
                )

                # Keep row with fewest NaNs -----------------
                soil_df["nan_count"] = soil_df.isna().sum(axis=1)

                # Sort: Fewest NaNs on top
                soil_df.sort_values("nan_count", ascending=True, inplace=True)

                # Drop duplicates on id_loc, keeping the 'best' one (first)
                soil_df.drop_duplicates(subset=["id_loc"], keep="first", inplace=True)

                # 4. Remove the helper column
                soil_df.drop(columns=["nan_count"], inplace=True)

                # Clean (Drop Unwanted Cols)
                # fmt: off
                cols_drop = [
                    "mukey", "nccpi3cot", "nccpi3sg", "farmlndcl", "muhelcl",
                    "muwathelcl", "muwndhelcl", "musym", "muname", "niccdcd", "iccdcd",
                ]
                # fmt: on
                cols_to_drop = list(set(cols_drop).intersection(set(soil_df.columns)))
                soil_df.drop(columns=cols_to_drop, inplace=True)
                soil_df.drop_duplicates(inplace=True)

                # Save Final
                soil_df.to_parquet(soil_path_final)
                print(f"    Saved: {soil_path_final}")

                # Optional: Delete batches after successful save
                # shutil.rmtree(soil_temp_dir)
            else:
                print("    [Error] No soil data found in batches.")

        else:
            print("    [Error] SSURGO data not loaded.")
    else:
        print(f"  Soil file exists: {soil_path_final}")


# ==============================================================================
# 3. MERGE YIELDS (Final Step)
# ==============================================================================


def merge_yields_final(crop, sub_dir):
    print(f"\n=== MERGING YIELDS WITH FEATURES ===")
    # Paths (Directly from the clean folder)
    clean_dir = f"/home/mandrini/repositories/seed_rec_revision_v2/data_work/tmp/{crop}/{sub_dir}"
    path_weather = os.path.join(clean_dir, "weather.parquet")
    path_soil = os.path.join(clean_dir, "soil.parquet")
    path_trials = f"/home/mandrini/repositories/seed_rec_revision_v2/data_work/data/{crop}/{sub_dir}/processed/trials_3.parquet"

    try:
        trials_df3 = pd.read_parquet(path_trials)
        soil_df = pd.read_parquet(path_soil)
        weather_df = pd.read_parquet(path_weather)
    except Exception as e:
        print(f"  [Fatal] Could not load inputs: {e}")
        return
    # Remove soil duplicates (NOTE: not sure why we have some)

    # Merge
    features_df1 = pd.merge(weather_df, soil_df, on="id_loc", how="left")

    yields_df = trials_df3.reset_index(drop=True)
    yields_df["plant_moy"] = yields_df["plant_moy"].astype(float).astype("int16")
    features_df1["plant_moy"] = features_df1["plant_moy"].astype(float).astype("int16")

    cols_merge = list(set(yields_df.columns).intersection(set(features_df1.columns)))

    # I belive that when a location has the same plant_doy in different years, the features will be duplicated
    # Drop duplicates
    features_df1.drop_duplicates(subset=cols_merge, inplace=True)

    if False:
        features_df1.loc[features_df1.duplicated(subset=cols_merge, keep=False)]
        filter_v = {
            "id_loc": "43.67833_-96.81267",
            # "plant_doy": 130,
            # "rm": 100,
            # "year": 2023,
        }
        features_df1.loc[
            (features_df1[list(filter_v)] == pd.Series(filter_v)).all(axis=1)
        ]

        weather_df.loc[(weather_df[list(filter_v)] == pd.Series(filter_v)).all(axis=1)]

        info_locs_gdf3.loc[(info_locs_gdf3["id_loc"] == filter_v["id_loc"])]
        sites_df.loc[(sites_df["id_loc"] == filter_v["id_loc"])]
        soil_df.loc[(soil_df["id_loc"] == filter_v["id_loc"])]

    features_df2 = pd.merge(yields_df, features_df1, how="left", on=cols_merge)
    if False:
        missing = features_df2.loc[features_df2["nccpi3corn"].isna()].drop_duplicates(
            "id_loc"
        )
        missing = features_df2.loc[features_df2["flood_days"].isna()].drop_duplicates(
            "id_loc"
        )

        missing["rm"].value_counts()
        missing["state_abbv"].value_counts()
        missing["source_name"].value_counts()

    nan_threshold = 10 if sub_dir == "icpt" else 100
    cols_with_many_nan = (features_df2.isna().sum(axis=0) > nan_threshold).sum()
    if cols_with_many_nan > 2:
        assert cols_with_many_nan > 2, "There are columns with many nan"
        print("Missing values per column")
        display(features_df2.isna().sum(axis=0).sort_values(ascending=False).head(10))

    assert len(yields_df) == len(features_df2), "Merge problem. Output has more rows"

    # For now drop missing soil features
    features_df2 = features_df2.dropna(subset=["nccpi3corn"]).reset_index(drop=True)

    move_to_front = [
        "id_loc",
        "id_trial",
        "year",
        "plant_moy",
        "product_brand",
        "rm",
        "brand_name",
        "product_clean",
        "rm_zone",
    ]
    features_df2 = set_col_order(features_df2, move_to_front)

    out_path = f"/home/mandrini/repositories/seed_rec_revision_v2/data_work/tmp/{crop}/{sub_dir}/features_final.parquet"
    out_dir = os.path.dirname(out_path)
    check_and_make_directory(out_dir)
    features_df2.to_parquet(out_path)
    print(f"  Final Features Saved: {out_path}")


# ==============================================================================
# MAIN
# ==============================================================================
if __name__ == "__main__":

    # 1. Generate & Clean Features (One Step)
    # delete_parquet_files(f"/home/mandrini/repositories/seed_rec_revision_v2/data_work/tmp/features/{crop}/{sub_dir}/raw/soil/") # Careful: soil batches
    # os.remove(f"/home/mandrini/repositories/seed_rec_revision_v2/data_work/tmp/features/{crop}/{sub_dir}/weather.parquet")
    # os.remove(f"/home/mandrini/repositories/seed_rec_revision_v2/data_work/tmp/features/{crop}/{sub_dir}/soil.parquet")

    generate_and_save_features(info_locs_gdf3, sub_dir, crop)

    # 2. Merge with Yields
    merge_yields_final(crop, sub_dir)

    print("\nPipeline Complete!")
    # /home/germanmandrini09/miniconda3/envs/seed_rec_env/bin/python /home/mandrini/repositories/seed_rec_modeling/dev_code/features/F1_get_features.py

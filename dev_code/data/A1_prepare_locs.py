import os
import sys
import numpy as np
import pandas as pd
import geopandas as gpd
from plotnine import *
from IPython.display import display


sys.path.append("/home/mandrini/repositories/")

from dagtools.dagtools.utils.plotting import DAG_palette, DAG_GREEN
from dagtools.dagtools.boundaries.boundaries import get_us_states 
from dagtools.dagtools.utils.general import check_and_make_directory
from ds_utils.utils import *
sys.path.insert(0, "/home/mandrini/repositories/seed_rec_revision_v2")
from dev_code.seeds_utils import *

pd.set_option("display.max_rows", 30)


# Define a function to extract letters up to the first number
def extract_letters(product):
    match = re.match(r"^[a-zA-Z]+", product)
    return match.group(0) if match else None


def clean_string(product_series: pd.Series) -> pd.Series:
    # Convert to string, lowercase the values
    product_clean = product_series.astype(str).str.lower().str.strip()

    # Remove non-alphanumeric characters
    product_clean = product_clean.str.replace(r"[^a-zA-Z0-9]", "", regex=True)

    # From corn icpt:
    # product_clean = product_clean.apply(lambda x: remove_prefix(x, "prefix"))

    # Remove specific substrings
    product_clean = product_clean.str.replace("brandblend", "").str.replace("-", "")

    # Remove "TM" from the end of a string
    product_clean = product_clean.str.replace(r"tm$", "", regex=True)

    return product_clean


def split_brand_from_product_str(trials_df):
    """
    This function splits some products that have part of the brand name
    """
    # Order:
    # 1: see if statement in combine_brand_names and find products that have part of the brand name
    # 2: see if statement in split_brand_from_product_str and find repeated prefixes

    # List of dictionaries with the parameters for each fix
    # fmt: off
    fixes = [
        {"brand_current": "^armor", "prod_str": "^armor", "brand_correct": "armorseed"},
        {"brand_current": "blue", "prod_str": "^river", "brand_correct": "blueriver"},
        {"brand_current": "cappel", "prod_str": "^seeds", "brand_correct": "cappelseed"},
        {"brand_current": "croplan", "prod_str": "^genetics", "brand_correct": "croplangenetics"},
        {"brand_current": "^df", "prod_str": "^seeds", "brand_correct": "dfseeds"},
        {"brand_current": "^fs", "prod_str": "^seed", "brand_correct": "fsseed"},
        {"brand_current": "^golden", "prod_str": "^harvest", "brand_correct": "goldenharvest"},
        {"brand_current": "gold", "prod_str": "^country", "brand_correct": "goldcountry"},
        {"brand_current": "great", "prod_str": "^harvestorg", "brand_correct": "greatharvest"},
        {"brand_current": "great", "prod_str": "^heart", "brand_correct": "greatheart"},
        {"brand_current": "innvictis", "prod_str": "^seed", "brand_correct": "innvictisseedsolutions"},
        {"brand_current": "kauffman", "prod_str": "^seeds", "brand_correct": "kauffman"},
        {"brand_current": "legend", "prod_str": "^seeds", "brand_correct": "legendseeds"},
        {"brand_current": "^lg", "prod_str": "^seeds", "brand_correct": "lgseeds"},
        {"brand_current": "midland", "prod_str": "^genetics", "brand_correct": "midlandgenetics"},
        {"brand_current": "miller", "prod_str": "^hybrids", "brand_correct": "miller"},
        {"brand_current": "mustang", "prod_str": "^seeds", "brand_correct": "mustang"},
        {"brand_current": "peterson", "prod_str": "^farms", "brand_correct": "peterson"},
        {"brand_current": "prairie", "prod_str": "^valley", "brand_correct": "prairievalley"},
        {"brand_current": "prairie", "prod_str": "^hybrids", "brand_correct": "prairiehybrids"},
        {"brand_current": "rea", "prod_str": "^hybrids", "brand_correct": "reahybrids"},
        {"brand_current": "^revere", "prod_str": "^revere", "brand_correct": "revereseed"},
        {"brand_current": "rush", "prod_str": "^seeds", "brand_correct": "rush"},
        {"brand_current": "seedgeneticsdirect", "prod_str": "^direct", "brand_correct": "seedgeneticsdirect"},
        {"brand_current": "^taylor", "prod_str": "^seedfarms", "brand_correct": "taylor"},
    ]
    # fmt: on

    # Loop through each fix
    fix = fixes[0]
    for fix in fixes:
        brand_current = fix["brand_current"]
        prod_str = fix["prod_str"]
        brand_correct = fix["brand_correct"]

        # Create a boolean mask for rows to fix
        idx_fix = (trials_df["product_clean"].str.contains(prod_str)) & (
            trials_df["brand_name"].str.contains(brand_current)
        )

        # Apply the fixes
        trials_df.loc[idx_fix, "product_clean"] = trials_df[
            "product_clean"
        ].str.replace(prod_str, "", regex=True)
        trials_df.loc[idx_fix, "brand_name"] = brand_correct

    if False:
        brand_str = "nupride"
        # Find prododucts for a brand to google the correct brand name
        sum2 = (
            trials_df.loc[trials_df["brand_name"].str.contains(brand_str).fillna(False)]
            .groupby(["source_name", "brand_name", "product_clean"])
            .size()
            .sort_values(ascending=False)
            # .reset_index(name="count")
        )
        sum2 = sum2.loc[sum2 > 2]

        sum2 = sum2.groupby("source_name").head(5)
        display(sum2)

    if False:  # Check Hybrids and Seeds (common mistakes)
        prod_str = "^seeds"  # hybrids seeds
        idx_fix = trials_df["product_clean"].str.contains(prod_str)
        trials_df.loc[idx_fix, ["product_clean", "brand_name"]].drop_duplicates()

    if False:  # Apply the function to the product column and create a new column
        trials_df["product_prefix"] = trials_df["product_clean"].apply(extract_letters)

        # prefix_sum = (
        #     trials_df["product_prefix"].value_counts().reset_index(name="count")
        # )
        prefix_sum = (
            trials_df.groupby(["source_name", "brand_name", "product_prefix"])
            .agg(
                count=("product_clean", "count"),
                product_sample=("product_clean", "first"),
            )
            .reset_index()
            .sort_values("count", ascending=False)
        )
        prefix_sum["product_prefix_len"] = prefix_sum["product_prefix"].apply(len)

        prefix_sum = prefix_sum.loc[
            (prefix_sum["count"] > 10)
            & (prefix_sum["product_prefix_len"] > 3)
            & (~prefix_sum["product_prefix"].str.contains("exp"))
        ]

        display(prefix_sum.head(20))

    return trials_df


def combine_brand_names(trials_df):
    """
    Cleans and standardizes the brand names in the specified column of the DataFrame.

    Args:
        trials_df (pd.DataFrame): The input DataFrame.
        column (str): The column containing brand names to clean.

    Returns:
        pd.DataFrame: The DataFrame with cleaned brand names.
    """
    # Define mapping of patterns to replacements
    brand_replacements = {
        "agarmour": "agarmour",
        "agrigold": "agrigold",
        "anderson": "anderson",
        "armor": "armorseed",
        "augusta": "augusta",
        "axis": "axis",
        "beck": "becks",
        "blueriver": "blueriver",
        "brevant": "brevant",
        "cappel": "cappelseed",
        "champion": "champion",
        "cornelius": "corneliusseed",
        "croplan": "croplangenetics",
        "dahlman": "dahlman",
        "dairyland": "dairyland",
        "duracrop": "duracrop",
        "donmario": "donmario",
        "gdm": "gdm",
        "dynagro": "dynagro",
        "ebberts": "ebbertsfieldseeds",
        "epley": "epley",
        "federal": "federal",
        "fontanelle": "fontanellehybrids",
        "^fs": "fsseed",
        "goldcountry": "goldcountry",
        "golden": "goldenharvest",
        "greatheart": "greatheart",
        "hefty": "hefty",
        "heine": "heine",
        "hubner": "hubner",
        "illini": "illinibrand",
        "innvictis": "innvictisseedsolutions",
        "integra": "integra",
        "jacobsen": "jacobsen",
        "jacobson": "jacobsen",
        "jung": "jungseedgenetics",
        "kauffman": "kauffman",
        "kruger": "kruger",
        "lakeview": "lakeviewfarms",
        "latham": "latham",
        "legacy": "legacyseeds",
        "legend": "legendseeds",
        "lewis": "lewis",
        "^lg": "lgseeds",
        "loyal": "loyal",
        "merschman": "merschman",
        "midatlantic": "midatlantic",
        "midland": "midlandgenetics",
        "midwest": "midwestseedgenetics",
        "miller": "miller",
        "missouri": "missouriu",
        "morsoy": "morsoyseed",
        "mustang": "mustang",
        "nupride": "nupridegenetics",
        "^nk": "nkbrand",
        "^nc": "ncplus",
        "nutech": "nutech",
        "ohlde": "ohlde",
        "paloma": "paloma",
        "partnersbrand": "partnersbrand",
        "peterson": "peterson",
        "phillips": "phillipsseedfarms",
        "pinecreek": "pinecreek",
        # "prairie|prarie": "prairiehybrids",
        "prairiehybrids": "prairiehybrids",
        "proharvest": "proharvest",
        "^rea": "reahybrids",
        "renk": "renk",
        "revere": "revereseed",
        "richandifc": "richlandifc",
        "rupp": "ruppseeds",
        "seedconsultants": "seedconsultants",
        "seitec": "seitec",
        "specialty": "specialtyhybrids",
        "stewart": "stewartseeds",
        "sunprairie": "sunprairie",
        "stine": "stine",
        "stone": "stone",
        "taylor": "taylor",
        "thunder": "thunder",
        "tracy": "tracyseeds",
        "titanpro": "titanpro",
        "viking": "vikingblueriver",
        "virtue": "virtue",
        "wellman": "wellmanseeds",
        "willcros": "willcrossseed",
        "wyckoff": "wyckoff",
        "wyffels": "wyffels",
        "xitavo": "xitavo",
        "zinesto": "zinesto",
    }

    if False:
        # Inspect if the product doesn't contain part of the brand name
        brand_str = "taylor"
        for brand_str in brand_replacements.keys():
            print(brand_str)

            # Find prododucts for a brand to google the correct brand name
            sum2 = (
                trials_df.loc[trials_df["brand_name"].str.contains(brand_str)]
                .groupby(["source_name", "brand_name", "product_clean"])
                .size()
                .sort_values(ascending=False)
                # .reset_index(name="count")
            )
            sum2 = sum2.loc[sum2 > 2]

            sum2 = sum2.groupby("source_name").head(5)
            display(sum2)

    # Apply replacements
    for pattern, replacement in brand_replacements.items():
        trials_df.loc[
            trials_df["brand_name"].str.contains(pattern, na=False, case=False),
            "brand_name",
        ] = replacement

    # Handle specific cases for 'none' and 'other'
    trials_df.loc[trials_df["brand_name"].isin(["none", "other"]), "brand_name"] = (
        np.nan
    )

    if False:  # EXPLORE:

        trials_df.loc[
            trials_df["brand_name"].str.contains("^rea"), "brand_name"
        ].value_counts()

    return trials_df["brand_name"]


def strip_trait(trials_df, crop):
    trials_df["pack"] = trials_df["product_clean"].apply(extract_letters_from_right)

    # Apply some cleaning functions for special cases (from icpt corn)
    trials_df["pack"] = trials_df["pack"].apply(lambda x: keep_suffix_only(x, "am"))
    trials_df["pack"] = trials_df["pack"].apply(lambda x: keep_suffix_only(x, "q"))
    trials_df["pack"] = trials_df["pack"].apply(lambda x: keep_suffix_only(x, "aml"))
    # trials_df.loc[trials_df["pack2"] != trials_df["pack"], ["pack", "pack2"]]

    tech_packs_dict = load_technologies(crop)

    if False:  # Cleaning code SC
        trials_df.loc[
            ~trials_df["pack"].isin(tech_packs_dict.keys()), "pack"
        ].value_counts().head(20)
        trials_df.loc[trials_df["pack"] == "d", "product_clean"].value_counts()
        trials_df.loc[trials_df["pack"] == "aml"]
        trials_df.loc[trials_df["product_clean"] == "h0881d"]

    if False:  # Cleaning code ICPT
        trials_df.loc[
            ~trials_df["pack"].isin(tech_packs_dict.keys()), "pack"
        ].value_counts().head(20)
        trials_df.loc[trials_df["pack"] == "q", "product_clean"].value_counts()
        trials_df.loc[trials_df["pack"] == "stx"]
        trials_df.loc[trials_df["product_clean"] == "dkc6270"]
        trials_df.loc[trials_df["product_clean"].str.contains("3105")]
        trials_df.loc[trials_df["product"] == "LG63C82DGVT2PRO"]
        trials_df.loc[trials_df["brand_name"] == "DuraCrop"].drop_duplicates(
            ["product_clean"]
        ).loc[:, "pack"].value_counts()

    # Remove packs that are not on the list
    trials_df.loc[~trials_df["pack"].isin(tech_packs_dict.keys()), "pack"] = ""

    # Remove 'pack' string from 'product_clean' if it appears at the end

    trials_df["product_clean"] = trials_df.apply(remove_suffix, axis=1)
    return trials_df


def get_product_brand(trials_df: pd.DataFrame) -> pd.Series:
    # Combine brand_name and product_clean after cleaning brand_name
    trials_df["product_brand"] = (
        trials_df["brand_name"] + "_" + trials_df["product_clean"]
    )

    return trials_df["product_brand"]


def save_trials(trials_df, initial_rows, initial_count_df, crop, sub_dir):
    # Convert dtypes and drop unnecesary columns
    trials_df.info()
    trials_df.dtypes.to_dict()
    data_schema = {
        # "location_name": "str",
        # "experiment": "str",
        # "book_name": "str",
        "id_trial": "str",
        "year": "int16",
        "brand_name": "str",
        "product": "str",
        "product_type": "str",
        "trait": "str",
        "product_clean": "str",
        "product_brand": "str",
        "pack": "str",
        "rm": "downcast_float",
        "rm_group": "str",
        "yield_kg_ha": "downcast_float",
        "moisture": "downcast_float",
        "source_name": "str",
    }

    # Filter the dictionary
    data_schema = {
        key: value for key, value in data_schema.items() if key in trials_df.columns
    }
    trials_df1 = convert_and_filter_df(trials_df, data_schema, filter_cols=True)
    trials_df1.info()
    final_rows = len(trials_df1)
    assert final_rows <= initial_rows, "There are more rows than before"

    # Display the Trials count
    final_cnt_df = (
        trials_df1.groupby("year").agg(final_cnt=("id_trial", "nunique")).reset_index()
    )
    trials_cnt_df = pd.merge(initial_count_df, final_cnt_df)
    display(trials_cnt_df)

    f_path = f"/home/mandrini/repositories/seed_rec_revision_v2/data_work/data/{crop}/{sub_dir}/processed/trials_1.parquet"
    check_and_make_directory(f_path)
    trials_df1.to_parquet(f_path)


def explore_source_by_state(info_locs_gdf1):
    count_df = (
        info_locs_gdf1.groupby(["source_name", "state_abbv"])
        .size()
        .reset_index(name="count")
    )
    # Pivot the table: `state_abbv` as rows and `source_name` as columns
    source_sum = pd.pivot_table(
        count_df,
        values="count",  # Use the column to aggregate
        index="state_abbv",  # Rows of the pivot table
        columns="source_name",  # Columns of the pivot table
        # aggfunc="size",  # Count occurrences
        fill_value=0,  # Replace NaN with 0
    )

    # Add a `Total` column by summing across rows
    source_sum["Total"] = source_sum.sum(axis=1)

    # Sort the DataFrame by the `Total` column in descending order
    source_sum = source_sum.sort_values(by="Total", ascending=False)

    # Reset the index for better readability (optional)
    source_sum = source_sum.reset_index()
    display(source_sum.head(20))


keep_states, rm_zone = None, True


def process_info_locs(info_locs_df, crop, sub_dir, keep_states=None, rm_zone=True):
    info_locs_gdf = gpd.GeoDataFrame(
        info_locs_df,
        geometry=gpd.points_from_xy(info_locs_df.farm_lon, info_locs_df.farm_lat),
        crs=4326,
    )

    info_locs_gdf.rename({"id_loc": "id_loc_orig"}, axis=1, inplace=True)

    info_locs_gdf["geometry"] = (
        info_locs_gdf["geometry"].to_crs("epsg:5070").buffer(100)
    )

    print(f"Found {len(info_locs_gdf)} Initial Locs")

    # --------------------------------------------------------------
    # Group locations that are within the buffer zone
    # --------------------------------------------------------------
    # https://stackoverflow.com/questions/73547342/how-to-find-intersecting-polygons-and-union-them-using-geopandas
    sites_gdf = info_locs_gdf[["geometry"]].dissolve().explode(index_parts=True)
    centroids_gdf = sites_gdf.copy()
    centroids_gdf["geometry"] = sites_gdf.centroid.to_crs("EPSG:4326")
    # Add state at the centroid of the loc
    states_gdf = get_us_states(coterminous=True).rename( #function cheked, it works fine
        {"name_abbv": "state_abbv"}, axis=1
    )
    centroids_gdf = gpd.sjoin(
        centroids_gdf,
        states_gdf[["state_abbv", "geometry"]],
        how="left",
        predicate="intersects",
    ).drop("index_right", axis=1)
    assert len(centroids_gdf) == len(
        sites_gdf
    ), "There are a different number of centroids"

    sites_gdf["lon"] = (centroids_gdf.centroid.x).round(5).astype(str)
    sites_gdf["lat"] = (centroids_gdf.centroid.y).round(5).astype(str)
    sites_gdf["state_abbv"] = centroids_gdf["state_abbv"]
    sites_gdf["id_loc"] = sites_gdf["lat"] + "_" + sites_gdf["lon"]

    sites_gdf["area_ha"] = sites_gdf["geometry"].area / 10000
    sites_gdf.sort_values("area_ha", ascending=False, inplace=True)
    sites_gdf.reset_index(drop=True, inplace=True)
    # Delete out of the US: wrong coordinates
    sites_gdf.dropna(subset=["state_abbv"], inplace=True)

    if True:
        sites_gdf["lon_m"] = sites_gdf.centroid.x
        sites_gdf["lat_m"] = sites_gdf.centroid.y
        g = (
            ggplot()
            + geom_point(
                sites_gdf,
                aes(x="lon_m", y="lat_m"),
                color=DAG_GREEN, #cheked
                size=0.01,
            )
            # + geom_map(sites_gdf, color=DAG_GREEN, fill=DAG_GREEN, size=0.5)
            + geom_map(states_gdf.to_crs("epsg:5070"), fill=None, color="black")
            + labs(title="All Input Locations")
            + theme_void()
            + theme(
                dpi=300,
                # panel_spacing=0.05,
                strip_text=element_text(
                    color="black",
                    size=11,
                    va="top",
                    ha="center",
                    backgroundcolor="white",
                ),  # Strip text properties
                plot_margin=0.01,
                # -----
                legend_position="bottom",
                # legend_box="vertical",
                # legend_justification="left",  # Aligns legends to the left
            )
        )
        display(g)
        f_path = f"/home/mandrini/repositories/seed_rec_revision_v2/data_work/figures/{crop}/{sub_dir}/all_locs_map.png"
        check_and_make_directory(f_path)
        g.save(
            f_path,
            dpi=300,
        )
        # sites_gdf.drop(["lon_m", "lat_m"], axis=1, inplace=True)

    print(f"Found {len(sites_gdf)} Unique Sites")
    # --------------------------------------------------------------
    # Add RM
    # --------------------------------------------------------------
    if rm_zone:
        file_dict = {"corn": "rm_zones4", "soybeans": "rm_zones2"}
        rm_gdf = gpd.read_file(
            f"/depot/ciampitti/data/mandrini/hybrids_rec_tool/data/{crop}/{file_dict[crop]}.gpkg"
        )
        # rm_gdf.to_file(
        #     "/depot/ciampitti/data/mandrini/hybrids_rec_tool/data/soybeans/tmp.gpkg",
        #     driver="GPKG",
        # )

        rm_gdf = rm_gdf.to_crs("EPSG:5070")
        sites_gdf = gpd.sjoin(
            sites_gdf,
            rm_gdf[["rm_zone", "geometry"]],
            how="left",
            predicate="intersects",
        ).drop("index_right", axis=1)

        # Some trials could overlap more than one rm zone. Keep one.
        sites_gdf.drop_duplicates("id_loc", inplace=True)

        if len(sites_gdf.loc[sites_gdf["rm_zone"].isna()]) > 0:
            print("Some sites don't have a RM")
            display(
                sites_gdf.loc[sites_gdf["rm_zone"].isna(), "state_abbv"]
                .value_counts()
                .reset_index()
            )
            sites_gdf.loc[sites_gdf["rm_zone"].isna()]

    # --------------------------------------------------------------
    # Add GDM Regions
    # --------------------------------------------------------------
    if True:

        gdm_gdf = get_gdm_regions()       

        sites_gdf.drop("gdm_region", axis=1, errors="ignore", inplace=True)
        sites_gdf = gpd.sjoin(
            sites_gdf,
            gdm_gdf[["gdm_region", "geometry"]],
            how="left",
            predicate="intersects",
        ).drop("index_right", axis=1)

        # Some trials could overlap more than one rm zone. Keep one.
        sites_gdf.drop_duplicates("id_loc", inplace=True)

        if len(sites_gdf.loc[sites_gdf["gdm_region"].isna()]) > 0:
            print("Some sites don't have a GDM zone")
            display(
                sites_gdf.loc[sites_gdf["gdm_region"].isna(), "state_abbv"]
                .value_counts()
                .reset_index()
            )
            sites_gdf.loc[sites_gdf["gdm_region"].isna()]

        gdm_gdf["gdm_region"].unique()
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
        if True:
            g = (
                ggplot()
                + geom_map(states_gdf.to_crs("epsg:5070"), fill=None, color="black")
                + geom_map(gdm_gdf, aes(fill="gdm_region"), alpha=0.5,  size=0.1,)
                + geom_point(
                    sites_gdf,
                    aes(x="lon_m", y="lat_m"),
                    color=DAG_DARKGREEN,
                    size=0.5,
                )
                + labs(title="", fill="")
                + scale_fill_manual(values=DAG_palette)
                + theme_void()
                + theme(
                    dpi=300,
                    # panel_spacing=0.05,
                    strip_text=element_text(
                        color="black",
                        size=8,
                        va="top",
                        ha="center",
                        backgroundcolor="white",
                    ),  # Strip text properties
                    plot_margin=0.001,  # minimal margin around the plot
                    # -----
                    legend_position="bottom",
                    # legend_box="vertical",
                    # legend_justification="left",  # Aligns legends to the left
                    legend_key_size=8,  # smaller boxes
                    legend_title=element_text(size=1),
                    legend_text=element_text(size=8),  # smaller font
                    legend_box_spacing=0.0001,  # ↓ reduce space between plot and legend
                )
                + guides(fill=guide_legend(nrow=3))  # arrange items into 2 rows
            )
            display(g)
            f_path = f"/home/mandrini/repositories/seed_rec_revision_v2/data_work/figures/{crop}/{sub_dir}/trials_gdm_regions_map.png"
            check_and_make_directory(f_path)
            g.save(
                f_path,
                dpi=300,
            )


            # sites_gdf.drop(["lon_m", "lat_m"], axis=1, inplace=True)

    # --------------------------------------------------------------
    # Replace the original geometry by the site geometry (merged buffered geometries)
    # --------------------------------------------------------------
    # Some sources already have the state, drop it
    info_locs_gdf.drop("state_abbv", axis=1, errors="ignore", inplace=True)

    # Add the id_loc
    info_locs_gdf1 = gpd.sjoin(
        info_locs_gdf,
        sites_gdf[["id_loc", "rm_zone", "gdm_region", "state_abbv", "geometry"]],
        how="left",
        predicate="intersects",
    ).drop("index_right", axis=1)

    # Add the geometry
    info_locs_gdf1 = pd.merge(
        info_locs_gdf1.drop("geometry", axis=1),
        sites_gdf[["id_loc", "geometry"]],
        how="left",
        on="id_loc",
    )

    # Drop Locs with Missing RM (they probably are in the west US)
    has_coords_idx = ~info_locs_gdf1["farm_lon"].isna()
    info_locs_gdf1.loc[has_coords_idx & (info_locs_gdf1["gdm_region"].isna())]
    info_locs_gdf1.loc[has_coords_idx & (info_locs_gdf1["state_abbv"].isna())]
    info_locs_gdf1.dropna(subset=["rm_zone", "state_abbv"], inplace=True)

    if True:
        # Compare regions between excel and shapefile:
        sum_df = info_locs_gdf1.groupby(["region", "gdm_region"]).size()
        sum_df.columns = ["region_excel", "region_shapefile", "trials_cnt"]
        sum_df.index.names = ["region_excel", "region_shapefile"]
        display(sum_df)

    info_locs_gdf1 = gpd.GeoDataFrame(info_locs_gdf1)
    if isinstance(keep_states, list):
        # Here to avoid error of missing RM zone for states I haven't draw yet
        info_locs_gdf1 = info_locs_gdf1.loc[
            info_locs_gdf1["state_abbv"].isin(keep_states)
        ].copy()

    return info_locs_gdf1


def fill_planting_dates(info_locs_gdf1):
    if False:
        info_locs_gdf1.loc[info_locs_gdf1["plant_doy"].isna()]

        # Summary of missing and not missing
        summary_df = (
            info_locs_gdf1.groupby(["rm_zone", "state_abbv"])
            .agg(
                missing=("plant_doy", lambda x: x.isna().sum()),
                not_missing=("plant_doy", lambda x: x.notna().sum()),
            )
            .reset_index()
            .sort_values("missing", ascending=False)
        )

        display(summary_df.head(20))

    # Fill Planting Date ------------------------------------------------------
    # info_locs_gdf1["plant_date"] = pd.to_datetime(info_locs_gdf1["plant_date"])
    # info_locs_gdf1["plant_doy"] = info_locs_gdf1["plant_date"].dt.dayofyear
    info_locs_gdf1["plant_doy_orig"] = info_locs_gdf1["plant_doy"].copy()

    # Fill missing DOY with the mean DOY by state x rm_zone x year
    info_locs_gdf1["plant_doy"] = info_locs_gdf1.groupby(
        ["state_abbv", "rm_zone", "year"]
    )["plant_doy"].transform(lambda x: x.fillna(x.mean()))

    # Fill missing DOY with the mean DOY by state x rm_zone
    info_locs_gdf1["plant_doy"] = info_locs_gdf1.groupby(["state_abbv", "rm_zone"])[
        "plant_doy"
    ].transform(lambda x: x.fillna(x.mean()))

    # Fill missing DOY with the mean DOY by RM zone
    info_locs_gdf1["plant_doy"] = info_locs_gdf1.groupby(["rm_zone"])[
        "plant_doy"
    ].transform(lambda x: x.fillna(x.mean()))

    # Check
    if False:
        info_locs_gdf1.loc[
            ~(info_locs_gdf1["plant_doy"].isna())
            & (info_locs_gdf1["plant_doy_orig"].isna())
        ]

        info_locs_gdf1.loc[
            (info_locs_gdf1["plant_doy_orig"].isna()),
            ["state_abbv", "rm_zone", "year", "plant_doy_orig", "plant_doy"],
        ]

    # Define a function to create a new plant_date from year and DOY
    def get_plant_date(row):
        if pd.isnull(row["plant_doy"]):
            return np.nan
        else:
            return pd.Timestamp(f"{int(row['year'])}-01-01") + pd.Timedelta(
                days=int(row["plant_doy"]) - 1
            )

    # Get plant date with mean DOY + row year
    info_locs_gdf1["plant_date"] = info_locs_gdf1.apply(
        lambda row: get_plant_date(row),
        axis=1,
    )

    # Drop columns
    info_locs_gdf1 = info_locs_gdf1.drop(columns=["plant_doy_orig"])
    # Convert to integer to avoid repeated values when building features
    info_locs_gdf1["plant_doy"] = info_locs_gdf1["plant_doy"].astype(int)
    info_locs_gdf1["plant_moy"] = info_locs_gdf1["plant_date"].dt.month

    assert (
        info_locs_gdf1["plant_date"].isna().sum() == 0
    ), "There are still missing planting dates"
    return info_locs_gdf1


def delete_not_standard_planting_dates(info_locs_gdf1):
    # Drop missing dates
    idx_missing = info_locs_gdf1["plant_date"].isna()
    print(f"There are {idx_missing.sum()} missing dates")
    info_locs_gdf1 = info_locs_gdf1.loc[~idx_missing].reset_index(drop=True).copy()

    info_locs_gdf1["plant_doy_rm"] = info_locs_gdf1.groupby(["rm_zone", "state_abbv"])[
        "plant_doy"
    ].transform("median")

    # Flag Proportion by Source---------------------------------------
    abs(info_locs_gdf1["plant_doy"] - info_locs_gdf1["plant_doy_rm"]).describe()
    idx_flag = abs(info_locs_gdf1["plant_doy"] - info_locs_gdf1["plant_doy_rm"]) > 30
    info_locs_gdf1["flag_date"] = np.where(idx_flag, 1, 0)

    flag_counts_df = (
        info_locs_gdf1.groupby(["source_name", "flag_date"])
        .size()
        .reset_index(name="count")
    )
    flag_wide_df = (
        pd.pivot_table(
            flag_counts_df, index="source_name", columns="flag_date", values="count"
        )
        .reset_index()
        .fillna(0)
    )
    if 1 not in flag_wide_df:
        print("There are no sources with flags")
        flag_wide_df[1] = 0

    flag_wide_df["flag_prop"] = (
        flag_wide_df[1] / (flag_wide_df[0] + flag_wide_df[1])
    ).round(2)
    flag_wide_df.sort_values("flag_prop", ascending=False, inplace=True)

    # Calculate total for each column and add as a new row
    total_row = flag_wide_df.sum(numeric_only=True)  # Sum only numeric columns
    total_row["source_name"] = "Total"  # Add a label for the row

    # Append the total row to the dataframe
    flag_wide_df = pd.concat([flag_wide_df, total_row.to_frame().T], ignore_index=True)

    print("Plant Date Flag Proportion")
    display(flag_wide_df)

    # Print Info
    # idx_drop = abs(info_locs_gdf1["plant_doy"] - info_locs_gdf1["plant_doy_rm"]) > 40
    # print(f"Dropping {idx_drop.sum()} not standard dates")
    if False:
        info_locs_gdf1.loc[
            (info_locs_gdf1["flag_date"] == 1)
            & (info_locs_gdf1["source_name"] == "ksu")
        ]
    # Drop flagged
    info_locs_gdf1 = info_locs_gdf1.loc[info_locs_gdf1["flag_date"] == 0].copy()
    info_locs_gdf1.drop(["plant_doy_rm", "flag_date"], axis=1, inplace=True)

    return info_locs_gdf1


def filter_matching_locations(info_locs_gdf1, crop, sub_dir):
    """
    Filter id_trial that are both in the locations and trials datasets

    """
    trials_df1 = pd.read_parquet(
        f"/home/mandrini/repositories/seed_rec_revision_v2/data_work/data/{crop}/{sub_dir}/processed/trials_1.parquet",
    )

    trials_df1["id_trial"] = trials_df1["id_trial"].astype(str).str.strip()
    info_locs_gdf1["id_trial"] = info_locs_gdf1["id_trial"].astype(str).str.strip()

    # We care that all the trials have a matching info_locs. But if some info_locs don't have a trial is not a problem
    missing_locs = trials_df1.loc[
        ~trials_df1["id_trial"].isin(info_locs_gdf1["id_trial"].unique()), "id_trial"
    ].unique()

    if len(missing_locs) > 0:
        missing_locs_len = len(missing_locs)
        print(f"There are {missing_locs_len} missing locs")
        print(missing_locs)

    if False:
        trials_df1.loc[trials_df1["id_trial"].isin(missing_locs)]

        trials_df1.loc[~trials_df1["id_trial"].isin(info_locs_df["id_trial"].unique())]
        info_locs_df.loc[info_locs_df["id_trial"].isin(missing_locs)]
        info_locs_df.loc[info_locs_df["farm_lat"].isna()]

        trials_df1.loc[
            trials_df1["id_trial"].isin(missing_locs), "source_name"
        ].value_counts()

        trials_df1.loc[
            trials_df1["id_trial"].isin(missing_locs), "id_trial"
        ].value_counts()
        cols_check = ["id_trial", "location_name", "year"]
        trials = trials_df1[cols_check].drop_duplicates()
        row = pd.DataFrame(
            {"id_trial": ["GM545"], "location_name": ["General Pico"], "year": [2024]}
        )
        trials2 = pd.concat([trials, row], ignore_index=True)
        locs = info_locs_gdf1[cols_check].drop_duplicates()
        check_df = pd.merge(trials2, locs, how="outer", on="id_trial")
        check_df[check_df.isna().any(axis=1)]
        check_df.loc[check_df["location_name_x"] != check_df["location_name_y"]]
        trials_df1.loc[trials_df1["book_name"] == "CF23CF23"]

    # Perform the intersection to filter both DataFrames
    id_both = set(trials_df1["id_trial"]).intersection(info_locs_gdf1["id_trial"])

    trials_df2 = trials_df1.loc[trials_df1["id_trial"].isin(id_both)].reset_index(
        drop=True
    )

    # Print products and counts---------------------------------------
    print("Summary by Source")
    counts_df = (
        trials_df2.groupby("source_name")
        .agg(
            years_nunique=("year", "nunique"),
            brands_nunique=("brand_name", "nunique"),
            product_nunique=("product", "nunique"),
            total_reps=("product", "count"),
        )
        .reset_index()
    )
    display(counts_df)
    # ---------------------------------------

    info_locs_gdf2 = info_locs_gdf1.loc[
        info_locs_gdf1["id_trial"].isin(id_both)
    ].reset_index(drop=True)

    # info_locs_gdf2.dtypes.to_dict()
    data_schema = {
        "source_name": "str",
        "id_trial": "str",
        "id_loc": "str",
        "id_loc_orig": "str",
        "book_name": "str",
        "rm_zone": "int16",
        "gdm_region": "str",
        "year": "int16",
        "state_abbv": "str",
        "farm_lat": "downcast_float",
        "farm_lon": "downcast_float",
        "coords_source": "str",
        "plant_date": "datetime64[ns]",
        "plant_doy": "downcast_float",
        "plant_moy": "downcast_float",
        "harvest_date": "datetime64[ns]",
        "field_comments_rating": "str",
        "crop_previous": "str",
        "row_width": "downcast_float",
        "plant_rate": "downcast_float",
        "tillage": "str",
        "irrigate": "str",
    }

    [i for i in info_locs_gdf2.columns if i not in data_schema.keys()]

    # Filter the dictionary
    data_schema = {
        key: value
        for key, value in data_schema.items()
        if key in info_locs_gdf2.columns
    }

    info_locs_gdf2 = convert_and_filter_df(
        info_locs_gdf2, data_schema, filter_cols=False
    )
    # Keep Geometry
    info_locs_gdf2 = info_locs_gdf2[list(data_schema.keys()) + ["geometry"]]

    info_locs_gdf2.to_file(
        f"/home/mandrini/repositories/seed_rec_revision_v2/data_work/data/{crop}/{sub_dir}/processed/info_locs_2.gpkg",
        driver="GPKG",
    )

    # Display the Trials count
    final_cnt_df = (
        trials_df2.groupby("year")
        .agg(
            trials_cnt=("id_trial", "nunique"),
            reps_cnt=("product_brand", "count"),
            product_unique=("product_brand", "nunique"),
        )
        .reset_index()
    )
    display(final_cnt_df)

    trials_df2.to_parquet(
        f"/home/mandrini/repositories/seed_rec_revision_v2/data_work/data/{crop}/{sub_dir}/processed/trials_2.parquet",
    )
    # trials_df2.info()

import pandas as pd
import geopandas as gpd
import re
import random
import string


def fahrenheit_to_celsius(fahrenheit):
    """
    Convert temperature from Fahrenheit to Celsius.

    Args:
        fahrenheit (float): Temperature in Fahrenheit.

    Returns:
        float: Temperature converted to Celsius.
    """
    celsius = (fahrenheit - 32) * 5 / 9
    return celsius


# def load_locations():
#     info_locs_gdf2 = gpd.read_file(
#         "/home/mandrini/repositories/seed_rec_revision_v2/data_work/data/seed_companies/processed/info_locs_gdf2.gpkg",
#     )
#     return info_locs_gdf2


def load_technologies(crop):
    if crop == "corn":
        technology_descriptions = {
            # Beck's: https://www.beckshybrids.com/products/corn/corn-trait-technologies
            # Pioneer: https://www.pioneer.com/content/dam/dpagco/pioneer/na/us/en/files/products/corn/DOC-Corn-Hybrid-Herbicide-Mgmt-Guide-Pioneer-NA_US-V1.pdf
            "am": "Optimum AcreMax insect protection system",
            "amt": "Optimum AcreMax TRIsect insect protection system",
            "aml": "Optimum AcreMax Leptra",
        }
    if crop == "soybeans":
        technology_descriptions = {
            "xtend": "Tolerance to dicamba and glyphosate.",
            "xtendflex": "Tolerance to dicamba, glyphosate, and glufosinate.",
            "conventional": "No GMO",
            "enlist": "Tolerance to 2,4-D choline, glyphosate, and glufosinate.",
        }
    # SORTING
    # sorted_dict = {key: technology_descriptions[key] for key in sorted(technology_descriptions)}
    # print(sorted_dict)

    return technology_descriptions


def get_feat_cols(features_df):

    feat_id = [
        "location_name",
        "id_loc",
        "id_trial",
        "year",
    ]

    feat_genetics = ["product_brand", "rm", "brand_name", "trait"]

    feat_spatial = [
        "lon",
        "lat",
        "rm_zone",
    ]

    feat_mgmt = ["plant_doy", "irrigate"]

    feat_soil = [
        "aws0_150",
        "soc0_20",
        "nccpi3corn",
        "nccpi3soy",
        "nccpi3all",
        "droughty",
        "pwsl1pomu",
        "iacornsr",
    ]
    feat_soil = [i for i in feat_soil if i in features_df.columns]

    pattern = re.compile(r"_G\d{1}$")  # 1 digit
    feat_weather_fixed = [col for col in features_df.columns if pattern.search(col)]

    pattern = re.compile(r"_M\d{1}")  # 1 digit
    feat_weather_monthly = [col for col in features_df.columns if pattern.search(col)]

    # Define the words to match
    words = ["emergence", "vegetative", "flowering", "grain_filling"]

    # Create a regex pattern to match any of the words
    pattern = "|".join(words)

    # Filter columns that contain any of the words and get their names
    feat_weather_stage = list(
        features_df.columns[features_df.columns.str.contains(pattern)]
    )
    cat_set = set(["irrigate"])
    feat_all_num = list(
        set(
            ["rm"]
            + feat_spatial
            + feat_mgmt
            + feat_soil
            # + feat_weather_fixed
            # + feat_weather_stage
            + feat_weather_monthly
        ).difference(cat_set)
    )
    feat_dict = {
        "id": feat_id,
        "genetics": feat_genetics,
        "spatial": feat_spatial,
        "mgmt": feat_mgmt,
        "soil": feat_soil,
        "weather_monthly": feat_weather_monthly,
        "weather_fixed": feat_weather_fixed,
        "weather_stage": feat_weather_stage,
    }
    return feat_all_num, feat_dict


def concatenate_elements(elements, separator="-"):
    """
    Concatenate elements of a list. If an element is a list of strings,
    concatenate each string with the given separator. If an element is a string,
    keep it as it is.

    Args:
    - elements (list): A list of elements where each element is either a string or a list of strings.
    - separator (str): A separator to use for concatenation of sublists.

    Returns:
    - list: A new list with concatenated sublists or original strings.
    """
    result = []
    for element in elements:
        if isinstance(element, list):
            result.append(separator.join(element))
        elif isinstance(element, str):
            result.append(element)
        else:
            raise ValueError("Element is neither a list of strings nor a string.")
    return result


# s = "p1082am"
# extract_letters_from_right(s)
def extract_letters_from_right(s):
    # Use a regular expression to find the position of two consecutive digits
    match = re.search(r"\d{2}", s[::-1])
    if match:
        # Extract substring from the right up to the match position
        pos = match.start()
        return s[-(pos):]
    return s


def remove_suffix(row):
    if (row["product_clean"].endswith(row["pack"])) & (row["pack"] != ""):
        return row["product_clean"][: -len(row["pack"])]
    return row["product_clean"]


def keep_suffix_only(string, suffix):
    # Removes digits that came with the pack by mistake
    # Regular expression to match strings ending with a digit followed by the specified suffix
    pattern = re.compile(rf"\d+{suffix}$")

    # Search for the pattern in the string
    match = pattern.search(string)
    if bool(match):
        return suffix
    else:
        return string


def remove_prefix(string, prefix):
    """
    Remove the prefix from strings in a pandas Series if the prefix is at the beginning of the string.

    Args:
    series (pd.Series): The pandas Series containing strings.
    prefix (str): The prefix to remove.

    Returns:
    pd.Series: A new pandas Series with the prefix removed from the strings.
    """
    if string.startswith(prefix):
        string = string[len(prefix) :]
    return string


# strings = [
#     "a8am",
#     "d1am",
#     "b6am",
#     "example",
#     "test5pm",
#     "a8aml",
#     "b9aml",
#     "c10q",
#     "d11q",
# ]
# results_am = {string: keep_suffix_only(string, "am") for string in strings}


def random_string(length=6):
    letters = string.ascii_lowercase
    return "".join(random.choice(letters) for i in range(length))


def get_sheet_id(crop):
    sheet_id = ""
    if crop == "corn":
        sheet_id = ""
    if crop == "soybeans":
        sheet_id = ""
    return sheet_id


def get_gdm_regions():
    gdm_gdf = gpd.read_file(
        f"/depot/ciampitti/data/mandrini/seed_rec_article/data/gdm_regions/USA_Microregiones_Macro.shp"
    )
    gdm_gdf.columns = gdm_gdf.columns.str.lower().str.replace(" ", "")
    gdm_gdf.rename({"macroregi": "gdm_region"}, axis=1, inplace=True)
    gdm_gdf["gdm_region"].unique()

    # gdm_region_rename_dict = {
    #     "Central Corn Belt CCB": "CCB",
    #     "Central Plains WEST": "WEST",
    #     "Deep South MDS": "MDS",
    #     "East Coast EC": "EC",
    #     "Eastern Corn Belt ECB": "ECB",
    #     "Great Lakes GL": "GL",
    #     "Mid South MDS": "MDS",
    #     "Northern Corn Belt NCB": "NCB",
    #     "Northern Plains MDK": "MDK",
    # }

    gdm_region_rename_dict = {
        "Central Corn Belt": "Central Corn Belt CCB",
        "Central Plains": "Central Plains CP",
        "Deep South": "Deep South DS",
        "Mid South": "Mid South MS",
        "East Coast": "East Coast EC",
        "Eastern Corn Belt": "Eastern Corn Belt ECB",
        "Great Lakes": "Great Lakes GL",
        "Northern Corn Belt": "Northern Corn Belt NCB",
        "Northern Plains": "Northern Plains NP",
    }

    gdm_gdf["gdm_region"] = gdm_gdf["gdm_region"].replace(gdm_region_rename_dict)

    gdm_gdf = gdm_gdf.to_crs("EPSG:5070")

    return gdm_gdf

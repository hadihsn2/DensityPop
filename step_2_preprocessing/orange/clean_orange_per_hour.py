"""
orange.py

Orange data for each hour
"""
from typing import Dict,List
import pandas as pd
import geopandas as gpd
from pathlib import Path
import yaml
# Read config file
with open("config/svi_config.yaml", "r") as file:
    config = yaml.safe_load(file)

INPUT_PATH:Path = Path(config["preprocessing"]["orange"]["hour"]["input_path"])
OUTPUT_PATH:Path = Path(config["preprocessing"]["orange"]["hour"]["output_path"])
COLUMNS_OF_INTEREST:List[str] = config["preprocessing"]["orange"]["hour"]["columns_of_interest"]
IRIS_PATH = Path(config["preprocessing"]["iris"]["output_path"])
DICT_PATH = Path(config["preprocessing"]["orange"]["dict"]["input_path"])
COLUMNS_OF_INTEREST_DICT = config["preprocessing"]["orange"]["dict"]["columns_of_interest"]
SHEET_NAME_DICT = config["preprocessing"]["orange"]["dict"]["sheet_name"]
KEEP_DOMESTIC_NUMBERS_ONLY:bool = config["preprocessing"]["orange"]["keep_domestic_numbers_only"]
CRS = config["projection"]["crs"]
PERIODS : list[int] = config["preprocessing"]["orange"]["hour"]["periods"]

def list_orange_paths() -> list[Path] :
    """Returns the list of orange paths"""
    list_paths : list[Path] = [] 
    for period in PERIODS:
        final_path:Path = Path(str(INPUT_PATH).format(hour=period))
        list_paths.append(final_path)
    return list_paths

def load_orange() -> list[pd.DataFrame] :
    """Loads Orange data"""
    paths = list_orange_paths().copy()
    list_data : list[pd.DataFrame] = []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"File not found at {path}")
        list_data.append(pd.read_csv(path, sep=";", usecols=COLUMNS_OF_INTEREST))
    return list_data

def merge_orange_datasets()-> pd.DataFrame:
    """Merges all Orange datasets for the desired day period"""
    list_to_str : list[str] = ["Heure", "Zone"]
    list_orange = load_orange()
    merged = pd.concat(list_orange)
    merged[list_to_str] = merged[list_to_str].astype(str).copy()

    print("Merging Orange sublists")

    return merged

def load_iris() -> gpd.GeoDataFrame:
    """Loads IRIS dataset with geometries"""
    path : Path = IRIS_PATH
    list_to_str : list[str] = ["code_iris"]

    if not path.exists():
        raise FileNotFoundError(f"File not found at {path}")
    print("Loading IRIS ...")
    gdf = gpd.read_file(path)

    gdf[list_to_str] = gdf[list_to_str].astype(str).copy()

    return gdf

def load_dict()-> pd.DataFrame:
    """Loads the translation sheet from Orange to IRIS ids"""
    path : Path = DICT_PATH
    list_to_str : list[str] = ["CODE_IRIS", "Lev3_NE_ID"]

    if not path.exists():
        raise FileNotFoundError(f"File not found at {path}")
    
    print("Loading translation sheet ...")
    dataframe = pd.read_excel(path, 
                              sheet_name="Dico_Iris2021_Lev1_2_3_original")
    
    dataframe[list_to_str]=dataframe[list_to_str].astype(str).copy()
    
    return dataframe
    
def translate_orange_ids(orange_id: str,
                         translation_sheet: pd.DataFrame) -> list[str]:
    """Returns the corresponding IRIS ID """

    #COL_ORANGE = "Lev3_NE_ID"
    #COL_IRIS   = "CODE_IRIS"

    len_orange_id = len(orange_id)

    if len_orange_id == 5 :
        return [orange_id]
    
    #elif len_orange_id == 6 :
    #    mask = translation_sheet[COL_ORANGE] == orange_id
    #    iris_codes = translation_sheet.loc[mask, COL_IRIS].tolist()
    #    return iris_codes
    
    elif len_orange_id == 8 : 
        orange_id = f"0{orange_id}"
        return [orange_id]
    elif len_orange_id == 9 and orange_id.isnumeric():
        return [orange_id]
    else :
        return []
    
def averaging_orange(orange_df : pd.DataFrame) -> pd.DataFrame:
    """
    Averaging orange data per week and per hour for each IRIS
    """
    averaged = (orange_df
                .groupby(["Zone", "Heure"])["Volume"]
                .mean()
                .reset_index())

    return averaged


def pop_distribution(iris: gpd.GeoDataFrame,
                     orange_df: pd.DataFrame,
                     translation_sheet: pd.DataFrame) -> pd.DataFrame:
    """
    - For each Orange zone, extract the corresponding IRIS geometry (or union of geometries)
    - Assigns population stock and density to each zone (real or pseudo-IRIS)
    - Zones missing geometry are removed
    - IRIS with no Orange data are filled with 0
    """

    print("Averaging Orange dataset...")
    orange_avg = averaging_orange(orange_df)

    # Translate Orange zone IDs to lists of IRIS codes
    orange_avg["iris_codes"] = orange_avg["Zone"].apply(
        lambda zid: translate_orange_ids(zid, translation_sheet)
    )

    # Drop zones with no IRIS match
    orange_avg = orange_avg[orange_avg["iris_codes"].apply(len) > 0].copy()

    iris = iris.to_crs(CRS)
    iris["admin_area_m2"] = iris.geometry.area

    print("Building zone geometries (union for grouped IRIS)...")
    records = []

    for _, row in orange_avg.iterrows():
        iris_codes  = row["iris_codes"]
        hour        = row["Heure"]
        pop_stock   = row["Volume"]

        # Select matching IRIS rows
        matched = iris[iris["code_iris"].isin(iris_codes)]

        if matched.empty:
            continue

        if len(matched) == 1:
            # Single IRIS : use the same geometry
            geom      = matched.geometry.iloc[0]
            area_m2   = matched["admin_area_m2"].iloc[0]
            code      = matched["code_iris"].iloc[0]
        else:
            # Multiple IRIS : union geometries -> pseudo-IRIS
            geom      = matched.geometry.union_all()   # shapely union of all geometries
            area_m2   = matched["admin_area_m2"].sum()
            # pseudo code : concatenation of sorted IRIS codes
            code      = "_".join(sorted(matched["code_iris"].tolist()))

        pop_density = pop_stock / area_m2 if area_m2 > 0 else float("nan")

        records.append({
            "code_iris": code,
            "hour":      hour,
            "pop_stock": pop_stock,
            "pop_density":  pop_density,
            "geometry":  geom,
        })

    result = gpd.GeoDataFrame(records, crs=CRS)

    # IRIS present in iris but absent from Orange -> add with 0
    matched_codes = set(
        code
        for codes in orange_avg["iris_codes"]
        for code in codes
    )
    missing_iris = iris[~iris["code_iris"].isin(matched_codes)][["code_iris", "geometry"]].copy()

    if not missing_iris.empty:
        # One row per missing IRIS per hour (volume = 0)
        hours = orange_avg["Heure"].unique()
        missing_records = []
        for _, row in missing_iris.iterrows():
            for hour in hours:
                missing_records.append({
                    "code_iris": row["code_iris"],
                    "hour": hour,
                    "pop_stock": 0.0,
                    "pop_density": 0.0,
                    "geometry":  row["geometry"],
                })
        missing_gdf = gpd.GeoDataFrame(missing_records, crs=CRS)
        result = pd.concat([result, missing_gdf], ignore_index=True)

    result = result[["code_iris", "hour", "pop_density", "pop_stock"]]

    print(f"IRIS/pseudo-IRIS filled with 0 : {(result['pop_stock'] == 0).sum()}/{len(result)}")
    print(f"Final dataset : {len(result)} rows, {result.shape[1]} columns")

    return result

def export_orange(df: pd.DataFrame, output_path : Path) -> None:
    """Exports processed Orange dataset"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, compression="brotli")
    print(f"Exported to {output_path}")

if __name__=="__main__":
    iris    = load_iris()
    orange  = merge_orange_datasets()
    t_sheet = load_dict()

    result  = pop_distribution(iris, orange, t_sheet)
    export_orange(result, OUTPUT_PATH)




"""
orange.py

Preprocessing of Orange Flux Vision data as truth data
"""

import pandas as pd
import geopandas as gpd
from pathlib import Path

PERIODS : list[int] = list(range(9,16)) # 9=10h and 15=16h
ORANGE_PATH = Path("data/raw/orange/BD_OrangeFluxVision_mars2025/BD_OrangeFluxVision_mars2025/Dataset Population_10157184")

DICT_PATH = Path("data/raw/orange/BD_OrangeFluxVision_mars2025/BD_OrangeFluxVision_mars2025/Documentation_17478694/Dico_Iris2021_Lev1_2_3_original_retreat_jb.xlsx")

IRIS_PATH = Path("data/cleaned/iris/iris_cleaned.gpkg") # already preprocessed

OUTPUT_PATH = Path("data/cleaned/orange/orange_cleaned.gpkg")

def list_orange_paths() -> list[Path] :
    """Returns the list of orange paths"""
    list_paths : list[Path] = [] 

    for period in PERIODS:
        child_path = Path(f"202603_Pop_Presence1h_202503-CNRS-Strasbourg_part{period}.csv")
        final_path : Path = ORANGE_PATH / child_path
        list_paths.append(final_path)

    return list_paths

def load_orange() -> list[pd.DataFrame] :
    """Loads Orange data"""
    paths = list_orange_paths().copy()
    list_data : list[pd.DataFrame] = []

    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"File not found at {path}")
        list_data.append(pd.read_csv(path, sep=";"))
    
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

    COL_ORANGE = "Lev3_NE_ID"
    COL_IRIS   = "CODE_IRIS"

    len_orange_id = len(orange_id)

    if len_orange_id == 5 :
        return [orange_id]
    elif len_orange_id == 6 :
        mask = translation_sheet[COL_ORANGE] == orange_id
        iris_codes = translation_sheet.loc[mask, COL_IRIS].tolist()
        return iris_codes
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
                     translation_sheet: pd.DataFrame) -> gpd.GeoDataFrame:
    """
    - Assigns population DENSITY(pers/iris_area) to each IRIS from Orange data
    - IRIS with no matching Orange data are filled with 0
    """
    print("Averaging Orange dataset ...")
    orange_avg = averaging_orange(orange_df)

    orange_avg["iris_codes"] = (orange_avg["Zone"].
                                apply(
        lambda zid: translate_orange_ids(zid, translation_sheet)
    ))

    # Here I compute the length of the iris combined group 
    orange_avg["n_iris"] = orange_avg["iris_codes"].apply(len)

    orange_avg = orange_avg.copy()
    orange_avg.loc[orange_avg["n_iris"] >= 2, "Volume"] = (
        orange_avg["Volume"] / orange_avg["n_iris"]
    )
    
    print("Rearranging IRIS codes in the dataset ...")
    # I explode the sublists of iris to have unique iris
    orange_exploded = (
        orange_avg
        .explode("iris_codes")
        .rename(columns={"iris_codes": "code_iris", "Heure": "heure", "Volume": "volume"})
        [["code_iris", "heure", "volume"]]
    )
    orange_exploded : pd.DataFrame = orange_exploded[orange_exploded["code_iris"] != ""]
    orange_exploded["code_iris"]  = orange_exploded["code_iris"].astype(str)

    iris_with_pop = iris.merge(orange_exploded, how="left", on="code_iris")

    iris_with_pop["volume"] = iris_with_pop["volume"].fillna(0)

    print("Computing the density of population per IRIS ...")
    # Here I create a density variable : density = pop_area / area_iris
    iris_with_pop = iris_with_pop.to_crs(2154)
    iris_with_pop["area_m2"] = iris_with_pop.geometry.area
    iris_with_pop["density"] = iris_with_pop["volume"] / iris_with_pop["area_m2"].replace(0, float("nan"))

    n_filled = (iris_with_pop["volume"] == 0).sum()
    print(f"IRIS filled with 0 : {n_filled}/{len(iris_with_pop)}")
    print(f"Final dataset : {len(iris_with_pop)} rows, {iris_with_pop.shape[1]} columns")

    # Renaming heure -> hour
    iris_with_pop = iris_with_pop.rename(columns={"heure":"hour"})
    
    # I remove unuseful columns
    iris_with_pop = iris_with_pop[["code_iris",
                                   "hour",
                                   "density",
                                   "geometry"]]
    return iris_with_pop

def export_orange(output_path : Path) -> None:
    """Exports processed Orange dataset"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_file(output_path, driver="GPKG")

if __name__=="__main__":
    iris        = load_iris()
    orange      = merge_orange_datasets()
    t_sheet     = load_dict()

    result      = pop_distribution(iris, orange, t_sheet)

    export_orange(OUTPUT_PATH)
    print(f"Exported to {OUTPUT_PATH}")




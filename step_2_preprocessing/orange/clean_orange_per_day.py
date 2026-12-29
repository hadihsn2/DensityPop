"""
orange_prep.py

Prepares orange data for deep learning study
Each .csv file contains zone_id and density(=stock of population/area of the zone) of population
"""

import pandas as pd
import geopandas as gpd
import os
from pathlib import Path
from typing import List
import yaml
# Read config file
with open("config/svi_config.yaml", "r") as file:
    config = yaml.safe_load(file)
INPUT_PATH:Path = Path(config["preprocessing"]["orange"]["day"]["input_path"])
OUTPUT_PATH:Path = Path(config["preprocessing"]["orange"]["day"]["output_path"])
COLUMNS_OF_INTEREST:List[str] = config["preprocessing"]["orange"]["day"]["columns_of_interest"]
KEY_WORD = config["preprocessing"]["orange"]["day"]["key_word"]
IRIS_INPUT_PATH = Path(config["preprocessing"]["iris"]["output_path"])
DICT_PATH = Path(config["preprocessing"]["orange"]["dict"]["input_path"])
COLUMNS_OF_INTEREST_DICT = config["preprocessing"]["orange"]["dict"]["columns_of_interest"]
SHEET_NAME_DICT = config["preprocessing"]["orange"]["dict"]["sheet_name"]
KEEP_DOMESTIC_NUMBERS_ONLY:bool = config["preprocessing"]["orange"]["keep_domestic_numbers_only"]
CRS = config["projection"]["crs"]
IRIS_INPUT_PATH = Path(config["preprocessing"]["iris"]["output_path_gpkg"])
KEEP_COL:List[str] = config["preprocessing"]["orange"]["keep_col"]
#ZoneEtude10418 -> iris grouped codes that should be excluded

def list_orange_names()->List[str]:
    """Returns a list of data files names in a directory"""
    path:Path = INPUT_PATH.parent
    to_exclude:List[str]=[]
    list_names:List[str] = os.listdir(path).copy()
    #print(f"Length list: {len(os.listdir(path))}")
    #print(f"List detected: {os.listdir(path)}")
    for index in range(len(list_names)):
        if not KEY_WORD in list_names[index] or not list_names[index][-3:] == "csv":
            to_exclude.append(list_names[index])
    print(len(list(filter(lambda x: x not in to_exclude, list_names))))
    print(list(filter(lambda x: x not in to_exclude, list_names)))
    return list(filter(lambda x: x not in to_exclude, list_names))

def load_iris(path : Path) -> gpd.GeoDataFrame :
    """Loads the IRIS with features"""
    if not path.exists():
        raise FileNotFoundError(f"IRIS doesn't exist at {path}")
    print(f"Loading IRIS with features from {path}\n")
    return gpd.read_parquet(path)

def all_orange_zones()-> pd.DataFrame:
    """Returns all orange zone codes in France"""
    path : Path = DICT_PATH
    list_to_str : list[str] = COLUMNS_OF_INTEREST_DICT
    if not path.exists():
        raise FileNotFoundError(f"File not found at {path}")
    #print("Loading translation sheet ...")
    dataframe = pd.read_excel(path, 
                              sheet_name=SHEET_NAME_DICT,
                              usecols= COLUMNS_OF_INTEREST_DICT)
    print("Translation sheet loaded!")
    dataframe[list_to_str]=dataframe[list_to_str].astype(str).copy()
    dataframe = dataframe.reset_index(drop=True)
    dataframe["dep"] = dataframe["INSEE_COM"].str[:2]
    return dataframe

def load_orange_data(index:int)->pd.DataFrame:
    """Loads a specific orange dataset"""
    path:Path = Path(str(INPUT_PATH).format(day=index))
    df = pd.read_csv(path, sep=";", usecols=COLUMNS_OF_INTEREST)
    if KEEP_DOMESTIC_NUMBERS_ONLY:
        df = df[df["Type"]==0].copy().reset_index(drop=True)
    df["ZoneActiviteHab"] = df["ZoneActiviteHab"].astype(str).copy()
    print("Orange dataset loaded correctly!")
    return df

def build_iris_area(iris: gpd.GeoDataFrame) -> pd.DataFrame:
    df= iris[["zone_id"]].copy()
    df["area_m2"] = iris.geometry.area
    return df

def orange_data_per_zone(zones:pd.DataFrame, 
                         list_orange_data:List[pd.DataFrame],
                         iris:gpd.GeoDataFrame)-> pd.DataFrame:
    """Re-writes orange data according to orange zones"""
    iris_area = build_iris_area(iris)
    iris_area = iris_area[iris_area["zone_id"].notna()].reset_index(drop=True)
    orange_zones =  zones.drop_duplicates(subset=["Lev3_NE_ID"], keep="first", inplace=False)
    orange_zones = orange_zones.reset_index(drop=True)
    for id_lev_0 in range(len(orange_zones)):
        if orange_zones["Lev3_NE_ID"].iloc[id_lev_0] is None:
            continue
        if "ZoneEtude" in str(orange_zones["Lev3_NE_ID"].iloc[id_lev_0]):
            continue 
        temp_value:int = 0
        for id_lev_1 in range(len(list_orange_data)):
            mask:pd.Series = list_orange_data[id_lev_1]["ZoneActiviteHab"].isin([orange_zones["Lev3_NE_ID"].iloc[id_lev_0]])
            if not mask.any():
                continue
            mask_index:int = mask[mask == True].index[0]
            zone_stock:int = list_orange_data[id_lev_1]["Volume"].iloc[mask_index]
            orange_zones.loc[id_lev_0, "stock"] = zone_stock + temp_value
            temp_value = orange_zones["stock"].iloc[id_lev_0]
            continue
        #print(f"Zone: {orange_zones['Lev3_NE_ID'][id_lev_0]} done!")
        continue
    orange_zones = orange_zones.rename(columns={"Lev3_NE_ID":"zone_id"})
    orange_zones = orange_zones.merge(iris_area, on="zone_id", how="left")
    area = orange_zones["area_m2"].replace(0, float("nan"))
    orange_zones["stock"] = orange_zones["stock"] / 7
    orange_zones["pop_density"] = orange_zones["stock"] / area
    final_orange = iris.merge(orange_zones,on="zone_id",how="left")
    final_orange = final_orange.fillna(0)
    final_orange = final_orange[KEEP_COL]
    return final_orange

def write_data(data_per_zone:pd.DataFrame)->None:
    """Writes a csv file per orange zone"""
    path:Path = OUTPUT_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    data_per_zone.to_parquet(path)
    print("Data correctly divided into orange zones!")

if __name__=="__main__":
    iris = load_iris(IRIS_INPUT_PATH)
    orange_files_names = list_orange_names()
    list_orange_data:List[pd.DataFrame] = [load_orange_data(index) for index in range(1,len(orange_files_names)+1)] 
    orange_zones:pd.DataFrame = all_orange_zones()
    data_per_zone:pd.DataFrame= orange_data_per_zone(orange_zones, list_orange_data,iris)
    write_data(data_per_zone)
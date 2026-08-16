"""
clean_iris.py

Cleans the IRIS dataset
"""

import geopandas as gpd
import pandas as pd
from pathlib import Path
import yaml
with open("config/svi_config.yaml", "r") as file:
    config = yaml.safe_load(file)

INPUT_PATH:Path = Path(config["preprocessing"]["iris"]["input_path"])
OUTPUT_PATH:Path = Path(config["preprocessing"]["iris"]["output_path"])
LAYER:str  = config["preprocessing"]["iris"]["layer"]
COLUMNS_OF_INTEREST = config["preprocessing"]["iris"]["columns_of_interest"]
CRS = config["projection"]["crs"]

def load_iris(path : Path) -> gpd.GeoDataFrame :
    """Loads grouped IRIS"""
    if not path.exists():
        raise FileNotFoundError(f"IRIS dataset doesn't exist at {path}")
    print(f"Loading IRIS from {path}\n")
    dataframe = gpd.read_file(path,layer=LAYER,columns=COLUMNS_OF_INTEREST)
    dataframe = dataframe.rename(columns={"NE_ID":"zone_id"})
    dataframe["zone_id"] = dataframe["zone_id"].astype(str).copy()
    dataframe = dataframe.reset_index(drop=True)
    return dataframe

def clean_iris(gdf : gpd.GeoDataFrame) -> gpd.GeoDataFrame : 
    """Cleans the IRIS dataset"""
    """
    cols = [col for col in COLUMNS_OF_INTEREST if col in gdf.columns]
    missing = set(COLUMNS_OF_INTEREST) - set(cols)
    if missing :
        print(f"Warning : columns not found and skipped {missing}") 
    """
    # Reprojection
    gdf_clean:gpd.GeoDataFrame = gdf.copy().to_crs(CRS) 
    # Remove null geometries and code_iris
    initial_len : int = len(gdf_clean)
    gdf_clean = gdf_clean[gdf_clean.geometry.notnull()]
    gdf_clean = gdf_clean[gdf_clean["zone_id"].notnull()]
    dropped = initial_len - len(gdf_clean)
    if dropped > 0 :
        print(f"Dropped {dropped} rows with missing geometry")
    # Correct invalid geometries
    invalid:pd.Series = ~gdf_clean.geometry.is_valid
    gdf_clean.loc[invalid,"geometry"] = gdf_clean.loc[invalid].buffer(0)
    print(f"Clean dataset: {len(gdf_clean)} IRIS, {len(gdf_clean.columns)} columns")
    return gdf_clean
    
def export_iris(output_path : Path, gdf : gpd.GeoDataFrame) -> None :
    """Exports the iris dataset"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_parquet(output_path)
    output_path_gpkg = output_path.parent / f"iris_cleaned.gpkg" 
    gdf.to_file(output_path_gpkg, driver="GPKG")
    print(f"The new IRIS exported to {output_path}")

if __name__=="__main__":
    raw = load_iris(INPUT_PATH)
    cleaned = clean_iris(raw)
    export_iris(OUTPUT_PATH, cleaned)


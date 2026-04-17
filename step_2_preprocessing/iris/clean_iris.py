"""
clean_iris.py

Cleans the IRIS dataset
"""

import geopandas as gpd
from pathlib import Path

INPUT_PATH = Path("data/raw/iris/iris_france_metropolitaine/IRIS-GE_3-0__GPKG_LAMB93_FXX_2025-01-01/IRIS-GE/1_DONNEES_LIVRAISON_2025-06-00081/IRIS-GE_3-0_GPKG_LAMB93_FXX-ED2025-01-01/iris.gpkg")
OUTPUT_PATH = Path("data/cleaned/iris/iris_cleaned.gpkg")
COLUMNS_OF_INTEREST = ["code_iris", "type_iris", "geometry"]
CRS = 2154

def load_iris(path : Path) -> gpd.GeoDataFrame :
    """Loads the iris dataset"""
    if not path.exists():
        raise FileNotFoundError(f"IRIS dataset doesn't exist at {path}")
    print(f"Loading IRIS from {path}\n")
    return gpd.read_file(path, layer = "iris")

def clean_iris(gdf : gpd.GeoDataFrame) -> gpd.GeoDataFrame : 
    """Cleans the IRIS dataset"""

    cols = [col for col in COLUMNS_OF_INTEREST if col in gdf.columns]
    missing = set(COLUMNS_OF_INTEREST) - set(cols)
    if missing :
        print(f"Warning : columns not found and skipped {missing}") 

    # Reprojection
    gdf_clean : gpd.GeoDataFrame = gdf[cols].copy().to_crs(CRS) 

    # Remove null geometries and code_iris
    initial_len : int = len(gdf_clean)
    gdf_clean = gdf_clean[gdf_clean.geometry.notnull()]
    gdf_clean = gdf_clean[gdf_clean["code_iris"].notnull()]
    dropped = initial_len - len(gdf_clean)
    if dropped > 0 :
        print(f"Dropped {dropped} rows with missing geometry")
    
    # Remove invalid geometries
    gdf_clean = gdf_clean[gdf_clean.geometry.is_valid]
    print(f"Clean dataset: {len(gdf_clean)} IRIS, {len(gdf_clean.columns)} columns")

    return gdf_clean
    
def export_iris(output_path : Path, gdf : gpd.GeoDataFrame) -> None :
    """Exports the iris dataset"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(output_path, driver="GPKG")
    print(f"The new IRIS exported to {output_path}")


if __name__=="__main__":
    raw = load_iris(INPUT_PATH)
    cleaned = clean_iris(raw)
    export_iris(OUTPUT_PATH, cleaned)


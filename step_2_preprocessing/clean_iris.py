"""
clean_iris.py

Cleans the IRIS dataset
"""

import geopandas as gpd
from pathlib import Path

INPUT_PATH = Path("data/raw/iris/1_DONNEES_LIVRAISON_2025-06-00080/IRIS-GE_3-0_GPKG_LAMB93_D067-ED2025-01-01/iris.gpkg")
OUTPUT_PATH = Path("data/cleaned/iris/iris_cleaned.gpkg")
COLUMNS_OF_INTEREST = ["code_iris", "geometry"]


def load_iris(path : Path) -> gpd.GeoDataFrame :
    """Loads the iris dataset"""
    if not path.exists():
        raise FileNotFoundError(f"IRIS dataset doesn't exist at {path}")
    print(f"Loading IRIS from {path}\n")
    return gpd.read_file(path, layer = "iris")

def clean_iris(gdf : gpd.GeoDataFrame, cols : list[str]) -> gpd.GeoDataFrame : 
    """Cleans the IRIS dataset"""

    gdf_clean = gdf[cols].copy()

    for col in gdf_clean.columns :
        gdf_clean[col] = gdf_clean[col].fillna(0)

    initial_len : int = len(gdf_clean)
    gdf_clean = gdf_clean[gdf_clean.geometry.notna()]
    dropped = initial_len - len(gdf_clean)
    if dropped > 0 :
        print(f"Dropped {dropped} rows with missing geometry")
    
    print(f"Clean dataset: {len(gdf_clean)} IRIS, {len(gdf_clean.columns)} columns")

    return gdf_clean
    
def export_iris(output_path : Path, gdf : gpd.GeoDataFrame) -> None :
    """Exports the iris dataset"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(output_path, driver="GPKG")
    print(f"The new IRIS exported to {output_path}")


if __name__=="__main__":
    raw = load_iris(INPUT_PATH)
    cleaned = clean_iris(raw, COLUMNS_OF_INTEREST)
    export_iris(OUTPUT_PATH, cleaned)


"""
features_iris.py

Features created :
- Area
- Compactness 
"""

import numpy as np
import geopandas as gpd
from pathlib import Path


INPUT_OUTPUT_PATH = Path("data/cleaned/iris/iris_cleaned.gpkg")
CRS = 2154

def load_iris(path : Path) -> gpd.GeoDataFrame :
    """Loads the IRIS cleaned dataset"""
    if not path.exists():
        raise FileNotFoundError(f"IRIS dataset doesn't exist at {path}")
    print(f"Loading cleaned IRIS from {path}\n")
    return gpd.read_file(path, layer = "iris_cleaned")


def create_features(gdf : gpd.GeoDataFrame) -> gpd.GeoDataFrame :
    """Creates IRIS features : area and compact space"""

    gdf_features = gdf.copy().to_crs(CRS)

    # Area in m2
    gdf_features["area_iris_m2"] = gdf_features.geometry.area

    # Compactness
    gdf_features["compactness"] = (
        4 * np.pi * gdf_features["area_iris_m2"] /
        (gdf_features.geometry.length ** 2))

    return gdf_features


def export_features(output_path : Path, gdf : gpd.GeoDataFrame) -> None :
    """Exports the IRIS cleaned dataset"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(output_path, driver="GPKG")
    print(f"The new IRIS with features exported to {output_path}")

if __name__=="__main__":
    cleaned = load_iris(INPUT_OUTPUT_PATH)
    cleaned_with_features = create_features(cleaned)
    export_features(INPUT_OUTPUT_PATH, cleaned_with_features)
 
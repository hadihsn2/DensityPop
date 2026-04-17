"""
merge_topo.py

Merges all topo_cleaned_{departements}.py
"""

import geopandas as gpd
import pandas as pd
from pathlib import Path


DEPARTEMENTS = list(range(1,96))
INPUT_PATH = Path("data/cleaned/topo")
OUTPUT_PATH = Path("data/cleaned/topo/topo_cleaned.gpkg")

def load_topo(dep : int) -> gpd.GeoDataFrame :
    """Load the cleaned BD_TOPO with features"""
    dep_str = str(dep).zfill(3)
    path = INPUT_PATH / f"topo_cleaned_{dep_str}.gpkg"
    if not path.exists():
        raise FileNotFoundError(f"Bd_TOPO does not exist at {path}")
    print(f"Loading BD_TOPO from {path}\n")
    return gpd.read_file(path)

def merge_all() -> gpd.GeoDataFrame :
    merged = None
    for dep in DEPARTEMENTS:
        gdf = load_topo(dep)
        if gdf is None:
            continue
        if merged is None:
            merged = gdf
        else:
            merged = gpd.GeoDataFrame(
                pd.concat([merged, gdf], ignore_index=True),
                crs=merged.crs
            )
    if merged is None:
        raise TypeError("No files found to merge")
    return merged

def export(gdf: gpd.GeoDataFrame) -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(OUTPUT_PATH, driver="GPKG")
    print(f"Merged file saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    merged = merge_all()
    export(merged)
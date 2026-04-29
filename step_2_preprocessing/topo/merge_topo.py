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
    dep_str = str(dep).zfill(2)
    path = INPUT_PATH / f"topo_cleaned_{dep_str}.gpkg"
    if not path.exists():
        raise FileNotFoundError(f"Bd_TOPO does not exist at {path}")
    print(f"Loading BD_TOPO from {path}\n")
    return gpd.read_file(path)

def merge_all() -> gpd.GeoDataFrame :
    gdfs = []

    for dep in DEPARTEMENTS:
        if dep==20:
            continue
        gdf = load_topo(dep)
        if gdf is not None:
            gdfs.append(gdf)
    if not gdfs:
        raise ValueError("No department files found to merge.")

    merged = gpd.GeoDataFrame(pd.concat(gdfs, ignore_index=True), crs=gdfs[0].crs)
    
    # Remove IRIS that appear in multiple departments (border IRIS)
    # Keep the first occurrence
    merged = merged.drop_duplicates(subset="code_iris", keep="first")

    print(f"Merged : {len(merged)} IRIS total")
    return merged

def export(gdf: gpd.GeoDataFrame) -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(OUTPUT_PATH, driver="GPKG")
    print(f"Merged file saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    merged = merge_all()
    export(merged)
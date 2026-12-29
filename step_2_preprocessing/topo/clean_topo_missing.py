"""
clean_topo.py

Extract columns of interest, clean and export BD TOPO building layer
"""
from typing import Dict, List
import geopandas as gpd
from pathlib import Path
import yaml
with open("config/svi_config_missing.yaml", "r") as file:
    config = yaml.safe_load(file)

INPUT_PATH:Path = Path(config["preprocessing"]["topo"]["input_path"])
INPUT_PATH_CORSE:Path = Path(config["preprocessing"]["topo"]["input_path_corse"])
OUTPUT_PATH = config["preprocessing"]["topo"]["inter_path"]
DEPARTMENTS:List[int] = config["preprocessing"]["topo"]["departments"]
COLUMNS_OF_INTEREST = config["preprocessing"]["topo"]["columns_of_interest"]
LAYER = config["preprocessing"]["topo"]["layer"]
CRS = config["projection"]["crs"]

def load_topo(dep : int) -> gpd.GeoDataFrame :
    """Load the raw BD_TOPO dataset"""
    if dep==96:
        path=INPUT_PATH_CORSE
    else :
        dep_str = str(dep).zfill(2)
        path : Path = Path(str(INPUT_PATH).format(dep=dep_str))
    if not path.exists():
        raise FileNotFoundError(f"Topo does not exist at {path}")
    print(f"Loading BD_TOPO from {path}\n")
    return gpd.read_file(path,layer=LAYER)

def clean_topo(gdf : gpd.GeoDataFrame)-> gpd.GeoDataFrame:
    """Extract data of interest and clean it"""
    cols = [c for c in COLUMNS_OF_INTEREST if c in gdf.columns]
    missing = set(COLUMNS_OF_INTEREST) - set(cols)
    if missing :
        print(f"Warning : columns not found and skipped {missing}") 
    # Reprojection
    gdf_clean: gpd.GeoDataFrame = gdf[cols].copy().to_crs(CRS) 
    # If Nb_ETAGES = NA -> NB_ETAGES = 1
    gdf_clean["nombre_d_etages"] = gdf_clean["nombre_d_etages"].fillna(1)
    # Removing null geometries
    initial_len : int = len(gdf_clean)
    gdf_clean = gdf_clean[gdf_clean.geometry.notnull()].reset_index(drop=True)
    dropped = initial_len - len(gdf_clean)
    if dropped > 0 :
        print(f"Dropped {dropped} rows with missing geometry")
    #Correcting geometries
    invalid = ~gdf_clean.geometry.is_valid
    n_invalid = invalid.sum()
    if n_invalid > 0:
        print(f"Fixing {n_invalid} invalid geometries")
        gdf_clean.loc[invalid, "geometry"] = gdf_clean.loc[invalid].buffer(0)
    print(f"Clean dataset: {len(gdf_clean)} buildings, {len(gdf_clean.columns)} columns")
    return gdf_clean

def export_topo(dep: int, gdf : gpd.GeoDataFrame, output_path : Path)-> None:
    """Export the cleaned GeoDataFrame to parquet"""
    if dep==96:
        dep_str = "R94"
    else:
        dep_str = str(dep)
    path : Path = Path(str(output_path).format(dep=dep_str))
    path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_parquet(path, compression="brotli")
    print(f"New BD TOPO for dep {dep_str} exported to {output_path}")

if __name__=="__main__":
    for dep in [6, 34, 35, 38, 44, 45, 49, 52, 55, 59, 67, 69, 73,75, 76, 77, 78, 84, 85, 91, 92, 93, 94, 95, 96]:
        if dep==20:
            continue
        raw = load_topo(dep)
        cleaned = clean_topo(raw)
        export_topo(dep, cleaned, OUTPUT_PATH)
"""
clean_topo.py

Extract columns of interest, clean and export BD TOPO building layer
"""

import geopandas as gpd
from pathlib import Path


DEPARTEMENTS = list(range(1,96))
INPUT_PATH = Path("data/raw/topo")
OUTPUT_PATH = Path("data/cleaned/topo")
COLUMNS_OF_INTEREST = ["nombre_de_logements", 
                       "nombre_d_etages", 
                       "hauteur", 
                       "nature", "geometry"]
CRS = 2154


def load_topo(dep : int) -> gpd.GeoDataFrame :
    """Load the raw BD_TOPO dataset"""
    
    dep_str = str(dep).zfill(2)
    path : Path = (INPUT_PATH / f"topo_D0{dep_str}" / 
                   f"BDTOPO_3-5_TOUSTHEMES_GPKG_LAMB93_D0{dep_str}_2025-12-15" /
                   "BDTOPO" /
                   "1_DONNEES_LIVRAISON_2025-12-00078" /
                   f"BDT_3-5_GPKG_LAMB93_D0{dep_str}_ED2025-12-15" /
                   f"BDT_3-5_GPKG_LAMB93_D0{dep_str}-ED2025-12-15.gpkg")

    if not path.exists():
        raise FileNotFoundError(f"Bd_TOPO does not exist at {path}")
    print(f"Loading BD_TOPO from {path}\n")
    return gpd.read_file(path,layer="batiment")


def clean_topo(gdf : gpd.GeoDataFrame)-> gpd.GeoDataFrame:
    """Extract data of interest and clean it"""
    cols = [c for c in COLUMNS_OF_INTEREST if c in gdf.columns]
    missing = set(COLUMNS_OF_INTEREST) - set(cols)
    if missing :
        print(f"Warning : columns not found and skipped {missing}") 
    
    # Reprojection
    gdf_clean : gpd.GeoDataFrame = gdf[cols].copy().to_crs(CRS) 

    # If Nb_ETAGES = NA -> NB_ETAGES = 1
    gdf_clean["nombre_d_etages"] = gdf_clean["nombre_d_etages"].fillna(1)

    # Removing null geometries
    initial_len : int = len(gdf_clean)
    gdf_clean = gdf_clean[gdf_clean.geometry.notnull()]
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
    dep_str = str(dep).zfill(2)
    path : Path = output_path / f"topo_cleaned_{dep_str}.gpkg"
    path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_parquet(path, compression="brotli")
    print(f"New BD TOPO for dep {dep_str} exported to {output_path}")


if __name__=="__main__":
    for dep in DEPARTEMENTS:
        if dep==20:
            continue
        raw = load_topo(dep)
        cleaned = clean_topo(raw)
        export_topo(dep, cleaned, OUTPUT_PATH)
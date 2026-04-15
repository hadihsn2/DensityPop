"""
clean_bd_topo.py

Extract columns of interest, clean and export BD TOPO building layer
"""

"""TODO
1. Faire un vrai traitement de données

"""

import geopandas as gpd
from pathlib import Path


INPUT_PATH = Path("data/raw/bd_topo/1_DONNEES_LIVRAISON_2025-03-00288/BDT_3-4_SHP_LAMB93_D067_ED2025-03-15/BATI/BATIMENT.shp")
OUTPUT_PATH = Path("data/cleaned/bd_topo/bd_topo_cleaned.gpkg")
COLUMNS_OF_INTEREST = ["ID", "NB_LOGTS", "NB_ETAGES", "HAUTEUR", "NATURE", "geometry"]

def load_bd_topo(path : Path) -> gpd.GeoDataFrame :
    """Load the raw bd_topo data"""
    if not path.exists():
        raise FileNotFoundError(f"Bd topo does not exist at {path}")
    print(f"Loading Bd topo from {path}\n")
    return gpd.read_file(path)


def clean_bd_topo(gdf : gpd.GeoDataFrame)-> gpd.GeoDataFrame:
    """Extract data of interest and clean it"""
    cols = [c for c in COLUMNS_OF_INTEREST if c in gdf.columns]
    missing = set(COLUMNS_OF_INTEREST) - set(cols)
    if missing :
        print(f"Warning : columns not found and skipped {missing}") 
    
    gdf_clean : gpd.GeoDataFrame = gdf[cols].copy() 

    for col in ["NB_LOGTS", "NB_ETAGES", "HAUTEUR"]:
        if col in gdf_clean.columns:
            gdf_clean[col] = gdf_clean[col].fillna(0)

    initial_len : int = len(gdf_clean)
    gdf_clean = gdf_clean[gdf_clean.geometry.notna()]
    dropped = initial_len - len(gdf_clean)
    if dropped > 0 :
        print(f"Dropped {dropped} rows with missing geometry")
    
    print(f"Clean dataset: {len(gdf_clean)} buildings, {len(gdf_clean.columns)} columns")

    return gdf_clean


def export_bd_topo(gdf : gpd.GeoDataFrame, output_path : Path)-> None:
    """Export the cleaned GeoDataFrame to GeoPackage"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(output_path, driver="GPKG")
    print(f"New Bd topo exported to {output_path}")


if __name__=="__main__":
    raw = load_bd_topo(INPUT_PATH)
    cleaned = clean_bd_topo(raw)
    export_bd_topo(cleaned, OUTPUT_PATH)
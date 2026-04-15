"""
clean_mobiliscope.py

Aggregates population counts into Mobiloscope sector geometries
"""

import geopandas as gpd
import pandas as pd
from pathlib import Path

INPUT_GDF_PATH = Path("data/raw/mobiliscope/strasbourg_secteurs.geojson")
NB_POP_PATH = Path("data/raw/mobiliscope/strasbourg_pop_pct.csv")
OUTPUT_PATH = Path("data/cleaned/mobiliscope/cleaned_mobiliscope.gpkg")
COLUMNS_OF_INTEREST : list[str] = ["district", "hour", "pop0", "geometry"]

JOIN_KEY_GDF = "district"
JOIN_KEY_POP = "district"

def load_sectors(path: Path) -> gpd.GeoDataFrame:
    """Load the Mobiloscope sector GeoJSON"""
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return gpd.read_file(path)


def load_population(path: Path) -> pd.DataFrame:
    """Load the Mobiloscope population CSV"""
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return pd.read_csv(path)


def merge_sectors_pop(
        pop : pd.DataFrame, 
        gdf : gpd.GeoDataFrame,
        left_on : str,
        right_on : str,
        cols : list[str]) -> gpd.GeoDataFrame:
    """Agregates the number of people into its own sectors"""
    
    gdf = gdf[cols].copy()

    if left_on not in gdf.columns:
        raise KeyError(f"Join key '{left_on}' not found in GeoDataFrame columns: {list(gdf.columns)}")
    if right_on not in pop.columns:
        raise KeyError(f"Join key '{right_on}' not found in CSV columns: {list(pop.columns)}")
    
    if gdf.CODE_SEC.dtype != pop.district.dtype : 
        gdf["CODE_SEC"] = gdf.CODE_SEC.astype("int32")
        pop["district"] = pop.district.astype("int32")

    merged = gdf.merge(pop, how="left", left_on=left_on, right_on=right_on)


    n_missing = merged["pop"].isna().sum() if "pop" in merged.columns else 0
    if n_missing > 0:
        print(f"Warning: {n_missing} sectors have no matching population data")
    print(f"Merged dataset: {len(merged)} sectors")
    return merged

def export_mobili(gdf : gpd.GeoDataFrame, output_path : Path) -> None : 
    """Exports the a GeoPackage with population in each sector"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(output_path, driver="GPKG")
    print(f"File exported to {output_path}")

if __name__=="__main__":
    gdf_sectors = load_sectors(INPUT_GDF_PATH)
    df_pop      = load_population(NB_POP_PATH)
    merged      = merge_sectors_pop(df_pop,gdf_sectors, 
                                    JOIN_KEY_GDF, 
                                    JOIN_KEY_POP, 
                                    COLUMNS_OF_INTEREST)
    export_mobili(merged, OUTPUT_PATH)
    




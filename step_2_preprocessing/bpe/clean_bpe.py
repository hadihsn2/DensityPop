"""
clean_bpe.py

cleans the BPE - geolocalized version
"""

import geopandas as gpd
import pandas as pd
from pathlib import Path

BPE_INPUT = Path("data/raw/bpe/bpe.parquet")
BPE_OUTPUT = Path("data/cleaned/bpe/bpe_cleaned.gpkg")
COLUMNS_OF_INTEREST = ["TYPEQU", # equipment type
                       "LAMBERT_X",    # X Lambert 93
                       "LAMBERT_Y",    # Y Lambert 93
                       "DEP",          # department
                       "DEPCOM",       # code commune
                        ]
#TYPEQU_PREFIXES = ["A", "C", "D", "F", "B", "E"]
CRS = 2154

def load_bpe(path : Path) -> pd.DataFrame:
    """Loads BPE"""
    if not path.exists():
        raise FileNotFoundError(f"File not found at {path}")
    print(f"Loading BPE from {path}...")
    return pd.read_parquet(path)
    
def clean_bpe(df: pd.DataFrame) -> gpd.GeoDataFrame:
    """
    - Select columns of interest
    - Filter relevant equipment types
    - Drop missing coordinates
    - Convert to GeoDataFrame
    """
    # Availables columns
    cols = [c for c in COLUMNS_OF_INTEREST if c in df.columns]
    missing = set(COLUMNS_OF_INTEREST) - set(cols)
    if missing:
        print(f"Warning: columns not found and skipped: {missing}")

    df_clean = df[cols].copy()
    """
    # Useful equipment types
    mask = df_clean["TYPEQU"].str[:2].isin(TYPEQU_PREFIXES) | \
        df_clean["TYPEQU"].str[:1].isin(TYPEQU_PREFIXES)
    df_clean = df_clean[mask].copy()
    """
    # Removes missing coordinates
    initial_len = len(df_clean)
    df_clean = df_clean.dropna(subset=["LAMBERT_X", "LAMBERT_Y"])
    dropped = initial_len - len(df_clean)
    if dropped > 0:
        print(f"Dropped {dropped} rows with missing coordinates.")

    # Convert coordinates to float
    df_clean["LAMBERT_X"] = df_clean["LAMBERT_X"].astype(float)
    df_clean["LAMBERT_Y"] = df_clean["LAMBERT_Y"].astype(float)

    # Create a GeoDataFrame
    gdf = gpd.GeoDataFrame(
        df_clean,
        geometry=gpd.points_from_xy(df_clean["LAMBERT_X"], df_clean["LAMBERT_Y"]),
        crs=CRS,
    )
    gdf = gdf.drop(columns=["LAMBERT_X", "LAMBERT_Y"])

    print(f"Clean BPE : {len(gdf)} equipments, {gdf.shape[1]} columns")
    return gdf


def export_bpe(gdf: gpd.GeoDataFrame, output_path: Path) -> None:
    """Export cleaned BPE to GeoPackage"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(output_path, driver="GPKG")
    print(f"BPE exported to {output_path}")


if __name__ == "__main__":
    df_raw = load_bpe(BPE_INPUT)
    gdf_clean = clean_bpe(df_raw)
    export_bpe(gdf_clean, BPE_OUTPUT)

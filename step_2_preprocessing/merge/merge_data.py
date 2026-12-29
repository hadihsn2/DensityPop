"""
merge_data.py

Merges all .parquet (OSM, SIRENE, ORANGE, BPE, IRIS, TOPO) into a unique parquet"""

from typing import List
import geopandas as gpd
import pandas as pd
from pathlib import Path
import yaml
with open("config/svi_config.yaml", "r") as file:
    config = yaml.safe_load(file)

CRS = config["projection"]["crs"]
INPUT_PATHS = config["preprocessing"]["merge"]["input_paths"]
OUTPUT_PATH_GEO = Path(config["preprocessing"]["merge"]["output_path_geo"])
OUTPUT_PATH_ML = Path(config["preprocessing"]["merge"]["output_path_ml"])
COLUMNS_TO_KM2: List[str] = config["preprocessing"]["merge"].get("columns_to_km2", [])

def load_data(path: Path) -> pd.DataFrame:
    """Load a cleaned dataset with features parquet"""
    if not path.exists():
        raise FileNotFoundError(f"{path.name} not found at {path}")
    print(f"Loading {path.name}...")
    df =  pd.read_parquet(path)
    for col in ["zone_id", "dep"]:
        if col in df.columns:
            df[col] = df[col].astype("string")
    return df

def load_iris(path:Path)-> gpd.GeoDataFrame:
    """Loads IRIS with geometries"""
    if not path.exists():
        raise FileNotFoundError(f"{path.name} not found at {path}")
    print(f"Loading {path.name}...")
    gdf = gpd.read_file(path)
    for col in ["zone_id", "dep"]:
        if col in gdf.columns:
            gdf[col] = gdf[col].astype("string")
    return gdf

def convert_to_km2(gdf: gpd.GeoDataFrame, columns: list[str]) -> gpd.GeoDataFrame:
    """Convert specified columns from per m2 to per km2"""
    for col in columns:
        if col in gdf.columns:
            gdf[col] = gdf[col] * 1_000_000
            print(f"Converted {col} to per km2")
        else:
            print(f"Warning: {col} not found in GeoDataFrame")
    return gdf

def merge_data_with_iris(
        dfs: list[pd.DataFrame],
        iris: gpd.GeoDataFrame,
        names: list[str]) -> gpd.GeoDataFrame:
    """
    Merge all feature datasets onto IRIS via zone_id key
    """
    result = iris.to_crs(CRS).copy()
    for df, name in zip(dfs, names):
        
        if "zone_id" not in df.columns:
            print(f"[{name}] Warning: no 'zone_id' column found, skipping")
            continue
        # Drop columns already present in result to avoid duplicates
        duplicate_cols = [
            c for c in df.columns
            if c in result.columns and c != "zone_id"
        ]
        if duplicate_cols:
            print(f"[{name}] Dropping duplicate columns: {duplicate_cols}")
            df = df.drop(columns=duplicate_cols)
        """
        if df["zone_id"].duplicated().any():
            raise ValueError(f"[{name}] dataset not aggregated at IRIS level")
        """
        result = result.merge(df, on="zone_id", how="left")
        print(f"[{name}] merged -> {result.shape[1]} columns total")

    numeric_cols = result.select_dtypes(include="number").columns
    result[numeric_cols] = (
        result[numeric_cols]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
        )

    print(f"\nFinal dataset : {len(result)} rows, {result.shape[1]} columns")
    return gpd.GeoDataFrame(result, crs=CRS)

def export_data(gdf : gpd.GeoDataFrame)-> None:
    """Export one geoparquet and one parquet with all the features created"""
    output_geo = OUTPUT_PATH_GEO 
    output_ml = OUTPUT_PATH_ML
    output_geo.parent.mkdir(parents=True, exist_ok=True)
    print(f"Exporting parquet to {output_geo.parent.name}")
    gdf.to_parquet(output_geo, compression="brotli")
    gdf.drop(columns="geometry").to_parquet(output_ml, compression="brotli")
    print(f"Data exported to {output_geo.parent.name}")

if __name__=="__main__":
    iris_path = next((p for p in INPUT_PATHS if "iris" in Path(p).parts), None)
    if iris_path is None:
        raise FileNotFoundError("No IRIS path found in INPUT_PATHS")

    other_paths:List[Path] = [Path(p) for p in INPUT_PATHS if p != iris_path]

    iris      = load_iris(Path(iris_path))
    data_list = [load_data(p) for p in other_paths]
    names     = [p.parent.name for p in other_paths]

    merged = merge_data_with_iris(data_list, iris, names)

    merged = convert_to_km2(merged, COLUMNS_TO_KM2)
    
    export_data(merged)


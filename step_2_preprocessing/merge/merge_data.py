"""
merge_data.py

Merges all .parquet (OSM, SIRENE, ORANGE, BPE, IRIS, BD_TOPO) into a unique parquet"""


import geopandas as gpd
import pandas as pd
from pathlib import Path

INPUT_PATHS = [
    Path("data/cleaned/iris/iris_cleaned.gpkg"),
    Path("data/cleaned/sirene/sirene_cleaned.parquet"),
    Path("data/cleaned/topo/topo_cleaned.parquet"),
    Path("data/cleaned/orange/orange_cleaned.parquet"),
    Path("data/cleaned/bpe/bpe_cleaned.parquet"),
    Path("data/cleaned/osm/osm_cleaned.parquet"),
]
OUTPUT_PATH = Path("data/cleaned")
CRS=2154

def load_data(path: Path) -> pd.DataFrame:
    """Load a cleaned dataset with features parquet"""
    if not path.exists():
        raise FileNotFoundError(f"{path.name} not found at {path}")
    print(f"Loading {path.name}...")
    return pd.read_parquet(path)

def load_iris(path:Path)-> gpd.GeoDataFrame:
    """Loads IRIS with geometries"""
    if not path.exists():
        raise FileNotFoundError(f"{path.name} not found at {path}")
    print(f"Loading {path.name}...")
    return gpd.read_file(path)

def merge_data_with_iris(
        gdfs: list[pd.DataFrame],
        iris: gpd.GeoDataFrame,
        names: list[str]) -> gpd.GeoDataFrame:
    """
    Merge all feature datasets onto IRIS via code_iris key
    Each source must already have a code_iris column (aggregated at IRIS level)
    """

    result = iris.to_crs(CRS).copy()

    for gdf, name in zip(gdfs, names):

        # Drop geometry 
        df = pd.DataFrame(gdf.drop(columns=["geometry"], errors="ignore"))

        if "code_iris" not in df.columns:
            print(f"[{name}] Warning: no 'code_iris' column found, skipping")
            continue

        # Drop columns already present in result to avoid duplicates
        duplicate_cols = [
            c for c in df.columns
            if c in result.columns and c != "code_iris"
        ]
        if duplicate_cols:
            print(f"[{name}] Dropping duplicate columns: {duplicate_cols}")
            df = df.drop(columns=duplicate_cols)
        """
        if df["code_iris"].duplicated().any():
            raise ValueError(f"[{name}] dataset not aggregated at IRIS level")
        """

        result = result.merge(df, on="code_iris", how="left")
        print(f"[{name}] merged -> {result.shape[1]} columns total")

    numeric_cols = result.select_dtypes(include="number").columns
    result[numeric_cols] = (
        result[numeric_cols]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
        )

    print(f"\nFinal dataset : {len(result)} rows, {result.shape[1]} columns")
    return gpd.GeoDataFrame(result, crs=CRS)

def export_data(path : Path,
                gdf : gpd.GeoDataFrame)-> None:
    """Export one geoparquet and one parquet with all the features created"""
    output_geo = path / "geodata_cleaned.parquet"
    output_ml = path / "data_cleaned.parquet"
    output_geo.parent.mkdir(parents=True, exist_ok=True)
    print(f"Exporting parquet to {output_geo.parent.name}")
    gdf.to_parquet(output_geo, compression="brotli")
    gdf.drop(columns="geometry").to_parquet(output_ml, compression="brotli")
    print(f"Data exported to {output_geo.parent.name}")

if __name__=="__main__":
    iris_path = next((p for p in INPUT_PATHS if "iris" in p.parts), None)
    if iris_path is None:
        raise FileNotFoundError("No IRIS path found in INPUT_PATHS")

    other_paths = [p for p in INPUT_PATHS if p != iris_path]

    iris      = load_iris(iris_path)
    data_list = [load_data(p) for p in other_paths]
    names     = [p.parent.name for p in other_paths]

    merged = merge_data_with_iris(data_list, iris, names)

    export_data(OUTPUT_PATH, merged)


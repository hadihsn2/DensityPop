"""
geostratification.py

- Each IRIS tagged with department and region in France
- Each IRIS tagged with either train or test
"""

import geopandas as gpd
import pandas as pd
from pathlib import Path
import numpy as np

INPUT_DATA = Path("data/cleaned/geodata_cleaned.parquet")
OUTPUT_DATA = Path("data/cleaned/data_cleaned_tagged.parquet")
OUTPUT_GEODATA = Path("data/cleaned/geodata_cleaned_tagged.parquet")
CRS=2154

def load_data(path : Path) -> gpd.GeoDataFrame:
    """Loads the whole dataset with features"""
    if not path.exists():
        raise FileNotFoundError(f"Parquet not found at {path.name}")
    print("Loading data ...")
    return gpd.read_parquet(path)

def tag_dep(data:gpd.GeoDataFrame)->gpd.GeoDataFrame:
    """Tags IRIS with departments and regions"""
    # Tag IRIS with departments
    data["nb_dep"] = data["zone_id"].str[:2]
    return data

def tag_train_test_dep(data: gpd.GeoDataFrame, test_size=0.3, seed=42):
    """Split by department"""

    np.random.seed(seed)

    deps = data["nb_dep"].unique()
    n_test = int(len(deps) * test_size)

    test_deps = np.random.choice(deps, size=n_test, replace=False)

    data["split_dep"] = data["nb_dep"].apply(
        lambda x: "test" if x in test_deps else "train"
    )

    print(f"Train deps: {len(deps) - n_test}, Test deps: {n_test}")
    return data


def export_data(data_path: Path,
                geodata_path: Path,
                gdf: gpd.GeoDataFrame)->None:
    """Exports new tagged dataset with features"""
    geodata_path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_parquet(geodata_path)
    df = gdf.drop(columns="geometry")
    df.to_parquet(data_path)
    print(f"Data exported to {geodata_path.parent.name}")
    

if __name__=="__main__":
    data = load_data(INPUT_DATA)

    data = tag_dep(data)

    # Split 1 : dep
    data = tag_train_test_dep(data)

    export_data(OUTPUT_DATA, OUTPUT_GEODATA, data)
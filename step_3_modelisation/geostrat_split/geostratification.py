"""
geostratification.py

- Each IRIS tagged with department and region in France
- Each IRIS tagged with either train or test
"""

import geopandas as gpd
import pandas as pd
from pathlib import Path
import numpy as np

INPUT_BOUNDARIES = Path("data/raw/admin_boundaries/ADMIN-EXPRESS-COG-CARTO_4-0__GPKG_LAMB93_FXX_2025-01-01/ADMIN-EXPRESS-COG-CARTO/1_DONNEES_LIVRAISON_2025-06-00146/ADE-COG-CARTO_4-0_GPKG_LAMB93_FXX-ED2025-01-01/ADE-COG-CARTO_4-0_GPKG_LAMB93_FXX-ED2025-01-01.gpkg")
INPUT_DATA = Path("data/cleaned/geodata_cleaned.parquet")
OUTPUT_DATA = Path("data/cleaned/data_cleaned_tagged.parquet")
OUTPUT_GEODATA = Path("data/cleaned/geodata_cleaned_tagged.parquet")
CRS=2154
TEST_REGIONS = [
    "Bretagne",
    "Occitanie",
    "Grand Est"
]

def load_data(path : Path) -> gpd.GeoDataFrame:
    """Loads the whole dataset with features"""
    if not path.exists():
        raise FileNotFoundError(f"Parquet not found at {path.name}")
    print("Loading data ...")
    return gpd.read_parquet(path)


def load_region(path:Path)->gpd.GeoDataFrame:
    """Loads regions administrative boundaries"""
    if not path.exists():
        raise FileNotFoundError(f"GeoPackage not found at {path.name}")
    print("Loading boundaries ...")
    return gpd.read_file(path, layer="region")

def tag_dep_reg(data:gpd.GeoDataFrame,
                regions:gpd.GeoDataFrame)->gpd.GeoDataFrame:
    """Tags IRIS with departments and regions"""
    # Tag IRIS with departments
    data["nb_dep"] = data["code_iris"].str[:2]

    regions = regions[["nom_officiel", "geometry"]]
    regions["name_reg"] = regions["nom_officiel"]
    regions = regions.drop(columns=["nom_officiel"])
    regions = regions.to_crs(CRS)
    tagged = gpd.sjoin(
        data,
        regions,
        how="left",
        predicate="intersects"
        ).drop(columns=["index_right"])
    return tagged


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

def tag_train_test_region(data: gpd.GeoDataFrame):
    """Split by region (manual)"""

    data["split_region"] = data["name_reg"].apply(
        lambda x: "test" if x in TEST_REGIONS else "train"
    )

    return data


def export_data(data_path: Path,
                geodata_path: Path,
                gdf: gpd.GeoDataFrame)->None:
    """Exports new tagged dataset with features"""
    geodata_path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_parquet(geodata_path, compression="brotli")
    df = gdf.drop(columns="geometry")
    df.to_parquet(data_path, compression="brotli")
    print(f"Data exported to {geodata_path.parent.name}")
    

if __name__=="__main__":
    data = load_data(INPUT_DATA)
    regions = load_region(INPUT_BOUNDARIES)

    data = tag_dep_reg(data, regions)

    # Split 1 : dep
    data = tag_train_test_dep(data)

    # Split 2 : reg
    data = tag_train_test_region(data)

    export_data(OUTPUT_DATA, OUTPUT_GEODATA, data)
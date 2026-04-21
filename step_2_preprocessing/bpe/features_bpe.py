"""
features_bpe.py

Creates BPE features aggregated at IRIS level:
- nb_schools    : count(TYPEQU starts with "C") per IRIS  -> school
- nb_shops      : count(TYPEQU starts with "A") per IRIS  -> commercial
- nb_health     : count(TYPEQU starts with "D")  per IRIS  -> health 
- equip_score   : weighted sum by equipment type per IRIS  -> service accessibility
"""

import geopandas as gpd
import pandas as pd
from pathlib import Path

BPE_INOUT_PATH  = Path("data/cleaned/bpe/bpe_cleaned.gpkg")
IRIS_INPUT_PATH = Path("data/cleaned/iris/iris_cleaned.gpkg")
CRS = 2154

# high weight -> equipment host a lot of people
EQUIPMENT_WEIGHTS = {
    "A": 2.0,   # food : highly frequented
    "B":  1.5,   # business not food
    "C": 3.0,   # teaching
    "D":  2.0,   # health
    "E":  1.0,   # transportation
    "F":  1.5,   # sports
}

def load_bpe(path: Path) -> gpd.GeoDataFrame:
    """Load cleaned BPE"""
    if not path.exists():
        raise FileNotFoundError(f"BPE not found at {path}")
    print(f"Loading BPE from {path}...")
    return gpd.read_file(path)


def load_iris(path: Path) -> gpd.GeoDataFrame:
    """Load cleaned IRIS boundaries."""
    if not path.exists():
        raise FileNotFoundError(f"IRIS not found at {path}")
    print(f"Loading IRIS from {path}...")
    return gpd.read_file(path, layer="iris_cleaned")


def equipment_score(typequ_series: pd.Series) -> float:
    """
    - Compute a weighted equipment score for a group of equipments
    - Each equipment is weighted by its category prefix (EQUIPMENT_WEIGHTS)
    - score = sum(weight_i) for all equipments in the IRIS
    """
    score = 0.0
    for code in typequ_series:
        for prefix, weight in EQUIPMENT_WEIGHTS.items():
            if str(code).startswith(prefix):
                score += weight
                break  # only one prefix per equipment
    return score


def create_features(
        bpe: gpd.GeoDataFrame,
        iris: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    - Tags each BPE equipment with its IRIS code
    - Aggregates features at IRIS level
    """

    bpe = bpe.to_crs(CRS)
    iris = iris.to_crs(CRS)

    # Spatial join
    tagged = gpd.sjoin(
        left_df=bpe,
        right_df=iris[["code_iris", "geometry"]],
        how="left",
        predicate="within",
    ).drop(columns=["index_right"], errors="ignore")

    # nb_schools 
    schools = (
        tagged[tagged["TYPEQU"].str.startswith("C")]
        .groupby("code_iris")
        .size()
        .rename("nb_schools")
        .reset_index()
    )

    # nb_shops
    shops = (
        tagged[tagged["TYPEQU"].str.startswith("A")]
        .groupby("code_iris")
        .size()
        .rename("nb_shops")
        .reset_index()
    )

    # nb_health
    health = (
        tagged[tagged["TYPEQU"].str.startswith("D")]
        .groupby("code_iris")
        .size()
        .rename("nb_health")
        .reset_index()
    )

    # equip_score 
    score = (
        tagged
        .groupby("code_iris")["TYPEQU"]
        .apply(equipment_score)
        .rename("equip_score")
        .reset_index()
    )

    # Merge to IRIS
    iris_features = iris.copy()
    for agg in [schools, shops, health, score]:
        iris_features = iris_features.merge(agg, on="code_iris", how="left")

    # 0 to IRIS with no equipment
    fill_cols = ["nb_schools", "nb_shops", "nb_health", "equip_score"]
    iris_features[fill_cols] = iris_features[fill_cols].fillna(0)

    print(f"Features created : {len(iris_features)} IRIS, {iris_features.shape[1]} columns")
    print(f"Columns : {iris_features.columns.tolist()}")

    # Keep wanted columns
    iris_features = iris_features[["code_iris",
                                   "nb_schools", 
                                   "nb_shops", 
                                   "nb_health", 
                                   "equip_score",
                                   "geometry"]]

    return iris_features


def export_features(gdf: gpd.GeoDataFrame, output_path: Path) -> None:
    """Export IRIS with BPE features"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(output_path, driver="GPKG")
    print(f"BPE features exported to {output_path}")


if __name__ == "__main__":
    bpe  = load_bpe(BPE_INOUT_PATH)
    iris = load_iris(IRIS_INPUT_PATH)
    iris_with_features = create_features(bpe, iris)
    export_features(iris_with_features, BPE_INOUT_PATH)
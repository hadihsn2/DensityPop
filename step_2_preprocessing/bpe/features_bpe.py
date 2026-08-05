"""
features_bpe.py
"""

import geopandas as gpd
import pandas as pd
from pathlib import Path
from typing import List, Dict
import yaml
with open("config/svi_config.yaml", "r") as file:
    config = yaml.safe_load(file)

INPUT_PATH:Path = Path(config["preprocessing"]["bpe"]["output_path"])
OUTPUT_PATH:Path = Path(config["preprocessing"]["bpe"]["output_path"])
EQUIPMENT_WEIGHTS:Dict = config["preprocessing"]["bpe"]["equipment_weights"]
IRIS_INPUT_PATH = Path(config["preprocessing"]["iris"]["output_path"])
CRS = config["projection"]["crs"]

def load_bpe(path: Path) -> gpd.GeoDataFrame:
    """Load cleaned BPE"""
    if not path.exists():
        raise FileNotFoundError(f"BPE not found at {path}")
    print(f"Loading BPE from {path}...")
    return gpd.read_parquet(path)

def load_iris(path: Path) -> gpd.GeoDataFrame:
    """Load cleaned IRIS boundaries"""
    if not path.exists():
        raise FileNotFoundError(f"IRIS not found at {path}")
    print(f"Loading IRIS from {path}...")
    gdf = gpd.read_parquet(path)
    gdf["zone_id"] = gdf["zone_id"].astype(str).copy()
    return gdf

def equipment_score(typequ_series: pd.Series) -> float:
    """
    - Compute a weighted equipment score for a group of equipments
    """
    score = 0.0
    for code in typequ_series:
        for prefix, weight in EQUIPMENT_WEIGHTS.items():
            if str(code).startswith(prefix):
                score += weight
                break  # only one prefix per equipment
    return score

def build_zone_area(iris: gpd.GeoDataFrame) -> pd.DataFrame:
    """
    Returns a DataFrame with zone_id and area_m2
    """
    df = iris[["zone_id"]].copy()
    df["area_m2"] = iris.geometry.area.round(2)
    return df

def normalize_by_area(agg: pd.DataFrame,
                      raw_col: str,
                      density_col: str,
                      iris_area: pd.DataFrame) -> pd.DataFrame:
    """
    Merges area onto agg then divides raw_col by area_m2
    Returns agg with density_col added and raw_col + area dropped
    """
    agg = agg.merge(iris_area, on="zone_id", how="left")
    area = agg["area_m2"].replace(0, float("nan"))
    agg[density_col] = agg[raw_col] / area
    return agg.drop(columns=[raw_col, "area_m2"])

def create_features(bpe: gpd.GeoDataFrame,
                    iris: gpd.GeoDataFrame) -> pd.DataFrame:
    """
    - Tags each BPE equipment with its zone code
    - Aggregates features at IRIS level and normalize
    """
    bpe  = bpe.to_crs(CRS)
    iris = iris.to_crs(CRS)
    iris_area:pd.DataFrame = build_zone_area(iris)

    tagged:gpd.GeoDataFrame = gpd.sjoin(
        left_df=bpe,
        right_df=iris,
        how="left",
        predicate="within").drop(columns=["index_right"], errors="ignore")

    # Remove observations with no zone_id
    tagged = tagged[~tagged["zone_id"].isna()].reset_index(drop=True)
    # Counts per type of equipment
    administrative:pd.DataFrame = (
                tagged[tagged["TYPEQU"].str.startswith("A")]
                .groupby("zone_id").size()
                .rename("nb_admin").reset_index()
            )
    shops:pd.DataFrame = (
            tagged[tagged["TYPEQU"].str.startswith("B")]
            .groupby("zone_id").size()
            .rename("nb_shops").reset_index()
        )
    schools:pd.DataFrame = (tagged[tagged["TYPEQU"].str.startswith("C")]
               .groupby("zone_id").size()
               .rename("nb_schools").reset_index()
    )
    health:pd.DataFrame = (
        tagged[tagged["TYPEQU"].str.startswith("D")]
        .groupby("zone_id").size()
        .rename("nb_health").reset_index()
    )
    transport:pd.DataFrame = (
            tagged[tagged["TYPEQU"].str.startswith("E")]
            .groupby("zone_id").size()
            .rename("nb_transport").reset_index()
        )
    sport:pd.DataFrame = (tagged[tagged["TYPEQU"].str.startswith("F")]
                        .groupby("zone_id").size()
                        .rename("nb_sport").reset_index())
    tourism:pd.DataFrame = (tagged[tagged["TYPEQU"].str.startswith("G")]
                .groupby("zone_id").size()
                .rename("nb_tourism").reset_index())
    score:pd.DataFrame = (
        tagged.groupby("zone_id")["TYPEQU"]
        .apply(equipment_score)
        .rename("equip_score").reset_index())

    # ── Normalize by area with merge
    administrative = normalize_by_area(administrative, "nb_admin", "admin_density", iris_area)
    transport = normalize_by_area(transport, "nb_transport", "transport_density", iris_area)
    sport = normalize_by_area(sport, "nb_sport", "sport_density",iris_area)
    tourism = normalize_by_area(tourism,"nb_tourism", "tourism_density", iris_area)
    schools = normalize_by_area(schools, "nb_schools",  "schools_density", iris_area)
    shops   = normalize_by_area(shops,   "nb_shops",    "shops_density", iris_area)
    health  = normalize_by_area(health,  "nb_health",   "health_density",  iris_area)
    score   = normalize_by_area(score,   "equip_score", "equip_score_density",  iris_area)

    # ── Merge all onto IRIS 
    iris_features:gpd.GeoDataFrame = iris.copy()
    for agg in [administrative, transport, sport, schools, tourism, shops, health, score]:
        iris_features = iris_features.merge(agg, on="zone_id", how="left")

    fill_cols = ["admin_density","transport_density","tourism_density","sport_density","schools_density", "shops_density", "health_density", "equip_score_density"]
    iris_features[fill_cols] = iris_features[fill_cols].fillna(0)

    iris_features = iris_features[[
        "zone_id",
        "admin_density",
        "transport_density",
        "tourism_density",
        "schools_density",
        "shops_density",
        "health_density",
        "equip_score_density"
    ]]

    print(f"Features created : {len(iris_features)} IRIS, {iris_features.shape[1]} columns")
    return iris_features


def export_features(df: pd.DataFrame, output_path: Path) -> None:
    """Export IRIS with BPE features"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, compression="brotli")
    print(f"BPE features exported to {output_path}")


if __name__ == "__main__":
    bpe  = load_bpe(INPUT_PATH)
    iris = load_iris(IRIS_INPUT_PATH)
    iris_with_features = create_features(bpe, iris)
    export_features(iris_with_features, OUTPUT_PATH)
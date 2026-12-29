"""
features_sirene.py
"""
from typing import Dict,List
import geopandas as gpd
import pandas as pd
import numpy as np
from pathlib import Path
import yaml
with open("config/svi_config.yaml", "r") as file:
    config = yaml.safe_load(file)

INPUT_PATH:Path = Path(config["preprocessing"]["sirene"]["output_path"])
OUTPUT_PATH:Path = Path(config["preprocessing"]["sirene"]["output_path"])
COLUMNS_OF_INTEREST:List[str] = config["preprocessing"]["sirene"]["columns_of_interest"]
CRS = config["projection"]["crs"]
IRIS_INPUT_PATH = Path(config["preprocessing"]["iris"]["output_path"])
TERTIARY_SECTIONS = config["preprocessing"]["sirene"]["active_sections"]

def load_iris(path: Path) -> gpd.GeoDataFrame:
    """Load cleaned IRIS boundaries"""
    if not path.exists():
        raise FileNotFoundError(f"IRIS not found at {path}")
    print(f"Loading IRIS from {path}...")
    gdf = gpd.read_parquet(path)
    gdf["zone_id"] = gdf["zone_id"].astype(str).copy()
    return gdf

def load_sirene(path : Path) -> gpd.GeoDataFrame:
    """Loads cleaned SIRENE"""
    if not path.exists():
        raise FileNotFoundError(f"SIRENE doesn't exist at {path}")
    print("Loading SIRENE with features from {path}\n")
    return gpd.read_parquet(path)

def build_iris_area(iris: gpd.GeoDataFrame) -> pd.DataFrame:
    """
    Returns a DataFrame with zone_id and area_m2
    """
    df = iris[["zone_id"]].copy()
    df["area_m2"] = iris.geometry.area.round(2)
    return df

def shannon_entropy(series: pd.Series) -> float:
    """
    Compute Shannon entropy of a categorical series
    H = -sum(p_i * log(p_i))
    Higher value = more diverse activity mix within the zone
    """
    proportions = series.value_counts(normalize=True)
    return -(proportions * np.log(proportions + 1e-9)).sum()

def compute_tertiary_ratio(group: pd.Series) -> float:
    """
    Compute the share of tertiary sector establishments for a zone
    tertiary_ratio = count(NAF in TERTIARY_SECTIONS) / count(total)
    """
    if len(group) == 0:
        return 0.0
    return group.isin(TERTIARY_SECTIONS).sum() / len(group)


def create_features(sirene: gpd.GeoDataFrame,
                    iris: gpd.GeoDataFrame) -> pd.DataFrame:
    """
    - Tags each SIRENE establishment with its zone code
    - Aggregates features at zone level
    """
    sirene = sirene.to_crs(CRS)
    iris = iris.to_crs(CRS)
    iris_area = build_iris_area(iris)
    # "86.90B" -> "B"
    sirene["naf_section"] = sirene["activitePrincipaleEtablissement"].str[-1].str.upper()
    # Each establishment with its zone
    tagged:gpd.GeoDataFrame = gpd.sjoin(left_df=sirene,
                       right_df=iris,
                       how="left",
                       predicate="within").drop(columns=["index_right"], errors="ignore")
    # Remove observations with no zone_id
    tagged = tagged[~tagged["zone_id"].isna()].reset_index(drop=True)
    # nb_companies and estimated_workers
    agg_base:pd.DataFrame = (tagged
                .groupby("zone_id")
                .agg(nb_companies = ("siret", "count"),
                     estimated_workers = ("estimated_workers", "sum"))
                .reset_index())

    agg_base = agg_base.merge(iris_area, on="zone_id", how="left")
    area:pd.Series = agg_base["area_m2"].replace(0, float("nan"))

    agg_base["nb_companies_density"] = agg_base["nb_companies"] / area
    agg_base["workers_density"]      = agg_base["estimated_workers"] / area

    agg_base = agg_base.drop(columns=["nb_companies", "estimated_workers", "area_m2"])

    # activity_diversity
    agg_shannon = (
        tagged
        .groupby("zone_id")["naf_section"]
        .apply(shannon_entropy)
        .rename("activity_diversity")
        .reset_index())

    # tertiary_ratio
    agg_tertiary = (
        tagged
        .groupby("zone_id")["naf_section"]
        .apply(compute_tertiary_ratio)
        .rename("tertiary_ratio")
        .reset_index())

    # Merge all features onto IRIS 
    iris_features = iris.copy()
    for agg in [agg_base, agg_shannon, agg_tertiary]:
        iris_features = iris_features.merge(agg, on="zone_id", how="left")

    # Fill IRIS with no establishments
    fill_cols = ["nb_companies_density", "workers_density", "activity_diversity", "tertiary_ratio"]
    iris_features[fill_cols] = iris_features[fill_cols].fillna(0)

    iris_features = iris_features.drop(columns=["geometry"]).copy()
    print(f"Features created : {len(iris_features)} IRIS, {iris_features.shape[1]} columns")
    print(f"Columns : {iris_features.columns.tolist()}")
    iris_features["activity_diversity"] = iris_features["activity_diversity"].clip(lower=0)
    return iris_features

def export_features(df: pd.DataFrame, output_path: Path) -> None:
    """Export IRIS with SIRENE features to parquet"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, compression="brotli")
    print(f"SIRENE features exported to {output_path}")

if __name__=="__main__":
    iris = load_iris(IRIS_INPUT_PATH)
    sirene = load_sirene(INPUT_PATH)
    sirene_features = create_features(sirene, iris)
    export_features(sirene_features, OUTPUT_PATH)

    

    

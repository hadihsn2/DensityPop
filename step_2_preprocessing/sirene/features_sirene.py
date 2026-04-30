"""
features_sirene.py

- nb_companies_density      : count(siret) / iris_area -> employment attractors
- workers_density : sum(estimated_workers) / iris_area -> workforce proxy
- activity_diversity: Shannon entropy on NAF sections per IRIS -> functional mix
- tertiary_ratio    : share of tertiary sector establishments per IRIS
"""

import geopandas as gpd
import pandas as pd
import numpy as np
from pathlib import Path

SIRENE_INPUT_PATH = Path("data/cleaned/sirene/sirene_cleaned.gpkg")
SIRENE_OUTPUT_PATH = Path("data/cleaned/sirene/sirene_cleaned.parquet")

IRIS_INPUT_PATH : Path = Path("data/cleaned/iris/iris_cleaned.gpkg")
CRS = 2154
TERTIARY_SECTIONS = ["G", "I", "J", "K", "M", "N", "L", "O", "P", "Q", "R", "S"]

def load_iris(path : Path) -> gpd.GeoDataFrame :
    """Loads the IRIS with features"""
    if not path.exists():
        raise FileNotFoundError(f"IRIS doesn't exist at {path}")
    print(f"Loading IRIS with features from {path}\n")
    return gpd.read_file(path, layer = "iris_cleaned")

def load_sirene(path : Path) -> gpd.GeoDataFrame:
    """Loads cleaned SIRENE"""
    if not path.exists():
        raise FileNotFoundError(f"SIRENE doesn't exist at {path}")
    print("Loading SIRENE with features from {path}\n")
    return gpd.read_file(path)

def build_iris_area(iris: gpd.GeoDataFrame) -> pd.DataFrame:
    """
    Returns a DataFrame with code_iris and admin_area_m2
    """
    df = iris[["code_iris"]].copy()
    df["admin_area_m2"] = iris.geometry.area
    return df

def shannon_entropy(series: pd.Series) -> float:
    """
    Compute Shannon entropy of a categorical series
    H = -sum(p_i * log(p_i))
    Higher value = more diverse activity mix within the IRIS
    """
    proportions = series.value_counts(normalize=True)
    return -(proportions * np.log(proportions + 1e-9)).sum()


def compute_tertiary_ratio(group: pd.Series) -> float:
    """
    Compute the share of tertiary sector establishments for a IRIS
    tertiary_ratio = count(NAF in TERTIARY_SECTIONS) / count(total)
    """
    if len(group) == 0:
        return 0.0
    return group.isin(TERTIARY_SECTIONS).sum() / len(group)


def create_features(
        sirene: gpd.GeoDataFrame,
        iris: gpd.GeoDataFrame) -> pd.DataFrame:
    """
    - Tags each SIRENE establishment with its IRIS code
    - Aggregates features at IRIS level
    """

    sirene = sirene.to_crs(CRS)
    iris = iris.to_crs(CRS)
    iris_area = build_iris_area(iris)

    # "G4711Z" -> "G"
    sirene["naf_section"] = sirene["activitePrincipaleEtablissement"].str[0].str.upper()

    # Each establishment with the IRIS
    tagged = gpd.sjoin(
        left_df=sirene,
        right_df=iris[["code_iris", "geometry"]],
        how="left",
        predicate="within",
    ).drop(columns=["index_right"], errors="ignore")

    # nb_companies and estimated_workers
    agg_base = (
        tagged
        .groupby("code_iris")
        .agg(
            nb_companies      = ("siret", "count"),
            estimated_workers = ("estimated_workers", "sum"),
        )
        .reset_index()
    )

    agg_base = agg_base.merge(iris_area, on="code_iris", how="left")
    area = agg_base["admin_area_m2"].replace(0, float("nan"))

    agg_base["nb_companies_density"] = agg_base["nb_companies"] / area
    agg_base["workers_density"]      = agg_base["estimated_workers"] / area

    agg_base = agg_base.drop(columns=["nb_companies", "estimated_workers", "admin_area_m2"])

    # activity_diversity
    agg_shannon = (
        tagged
        .groupby("code_iris")["naf_section"]
        .apply(shannon_entropy)
        .rename("activity_diversity")
        .reset_index()
    )

    # tertiary_ratio
    agg_tertiary = (
        tagged
        .groupby("code_iris")["naf_section"]
        .apply(compute_tertiary_ratio)
        .rename("tertiary_ratio")
        .reset_index()
    )

    # Merge all features onto IRIS 
    iris_features = iris.copy()
    for agg in [agg_base, agg_shannon, agg_tertiary]:
        iris_features = iris_features.merge(agg, on="code_iris", how="left")

    # Fill IRIS with no establishments
    fill_cols = ["nb_companies_density", "workers_density", "activity_diversity", "tertiary_ratio"]
    iris_features[fill_cols] = iris_features[fill_cols].fillna(0)

    iris_features = iris_features.drop(columns=["geometry"]).copy()
    print(f"Features created : {len(iris_features)} IRIS, {iris_features.shape[1]} columns")
    print(f"Columns : {iris_features.columns.tolist()}")
    return iris_features


def export_features(df: pd.DataFrame, output_path: Path) -> None:
    """Export IRIS with SIRENE features to parquet"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, compression="brotli")
    print(f"SIRENE features exported to {output_path}")

if __name__=="__main__":
    iris = load_iris(IRIS_INPUT_PATH)
    sirene = load_sirene(SIRENE_INPUT_PATH)
    sirene_features = create_features(sirene, iris)
    export_features(sirene_features, SIRENE_OUTPUT_PATH)

    

    

"""
features_bpe.py

Creates BPE features aggregated at IRIS level:
- schools_density    : count(TYPEQU starts with "C") / iris_area  -> school
- shops_density      : count(TYPEQU starts with "A") iris_area -> commercial
- health_density     : count(TYPEQU starts with "D")  iris_area  -> health 
- equip_score_density   : weighted equipment score / area_iris -> service accessibility
"""

import geopandas as gpd
import pandas as pd
from pathlib import Path

BPE_INPUT_PATH  = Path("data/cleaned/bpe/bpe_cleaned.gpkg")
BPE_OUTPUT_PATH  = Path("data/cleaned/bpe/bpe_cleaned.parquet")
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
    """Load cleaned IRIS boundaries"""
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

def build_iris_area(iris: gpd.GeoDataFrame) -> pd.DataFrame:
    """
    Returns a DataFrame with code_iris and admin_area_m2
    """
    df = iris[["code_iris"]].copy()
    df["admin_area_m2"] = iris.geometry.area
    return df

def normalize_by_area(agg: pd.DataFrame,
                      raw_col: str,
                      density_col: str,
                      iris_area: pd.DataFrame) -> pd.DataFrame:
    """
    Merges area onto agg then divides raw_col by admin_area_m2
    Returns agg with density_col added and raw_col + area dropped
    """
    agg = agg.merge(iris_area, on="code_iris", how="left")
    area = agg["admin_area_m2"].replace(0, float("nan"))
    agg[density_col] = agg[raw_col] / area
    return agg.drop(columns=[raw_col, "admin_area_m2"])


def create_features(
        bpe: gpd.GeoDataFrame,
        iris: gpd.GeoDataFrame) -> pd.DataFrame:
    """
    - Tags each BPE equipment with its IRIS code
    - Aggregates features at IRIS level and normalize
    """

    bpe  = bpe.to_crs(CRS)
    iris = iris.to_crs(CRS)

    iris_area = build_iris_area(iris)

    tagged = gpd.sjoin(
        left_df=bpe,
        right_df=iris[["code_iris", "geometry"]],
        how="left",
        predicate="within",
    ).drop(columns=["index_right"], errors="ignore")

    # ── Raw counts
    schools = (
        tagged[tagged["TYPEQU"].str.startswith("C")]
        .groupby("code_iris").size()
        .rename("nb_schools").reset_index()
    )
    shops = (
        tagged[tagged["TYPEQU"].str.startswith("A")]
        .groupby("code_iris").size()
        .rename("nb_shops").reset_index()
    )
    health = (
        tagged[tagged["TYPEQU"].str.startswith("D")]
        .groupby("code_iris").size()
        .rename("nb_health").reset_index()
    )
    score = (
        tagged.groupby("code_iris")["TYPEQU"]
        .apply(equipment_score)
        .rename("equip_score").reset_index()
    )

    # ── Normalize by area with merge 
    schools = normalize_by_area(schools, "nb_schools",  "schools_density",      iris_area)
    shops   = normalize_by_area(shops,   "nb_shops",    "shops_density",        iris_area)
    health  = normalize_by_area(health,  "nb_health",   "health_density",       iris_area)
    score   = normalize_by_area(score,   "equip_score", "equip_score_density",  iris_area)

    # ── Merge all onto IRIS 
    iris_features = iris.copy()
    for agg in [schools, shops, health, score]:
        iris_features = iris_features.merge(agg, on="code_iris", how="left")

    fill_cols = ["schools_density", "shops_density", "health_density", "equip_score_density"]
    iris_features[fill_cols] = iris_features[fill_cols].fillna(0)

    iris_features = iris_features[[
        "code_iris",
        "schools_density",
        "shops_density",
        "health_density",
        "equip_score_density",
    ]]

    print(f"Features created : {len(iris_features)} IRIS, {iris_features.shape[1]} columns")
    return iris_features


def export_features(df: pd.DataFrame, output_path: Path) -> None:
    """Export IRIS with BPE features"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, compression="brotli")
    print(f"BPE features exported to {output_path}")


if __name__ == "__main__":
    bpe  = load_bpe(BPE_INPUT_PATH)
    iris = load_iris(IRIS_INPUT_PATH)
    iris_with_features = create_features(bpe, iris)
    export_features(iris_with_features, BPE_OUTPUT_PATH)
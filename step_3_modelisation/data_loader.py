"""
data_loader.py

- Opens all data sources
- Merges all datasets onto IRIS boundaries via code_iris
- Splits into train and test sets
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path

INPUT_PATH: Path = Path("data/cleaned/data_cleaned.parquet")

TARGET = "pop_density"

FEATURES = [
    # BPE
    "schools_density",
    "shops_density",
    "health_density",
    "equip_score_density",
    # TOPO
    "total_footprint_area_density",
    "total_building_area_density",
    "mean_height",
    "mean_nb_floors",
    "residential_ratio",
    "activity_ratio",
    "built_density",
    # Orange
    #"pop_stock",
    "hour",
    # SIRENE
    "nb_companies_density",
    "workers_density",
    "activity_diversity",
    "tertiary_ratio",
    # OSM
    "poi_density",
    "nb_restaurants_density",
    "nb_transports_density",
    "nb_leisure_density",
    "road_length_density",
    "primary_road_ratio",
    "connectivity",
]

CRS = 2154
RANDOM_STATE = 42
TEST_SIZE = 0.3

def load_data(path : Path) -> pd.DataFrame:
    """Loads the whole dataset with features"""
    if not path.exists():
        raise FileNotFoundError(f"GeoPackage not found at {path.name}")
    print("Loading data ...")
    return pd.read_parquet(path)
    

def train_val_test_split(
        df: pd.DataFrame,
        ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split merged data into train and test sets"""

    if TARGET not in df.columns:
        raise KeyError(f"Target '{TARGET}' not found in dataframe.")

    available = [col for col in FEATURES if col in df.columns]
    missing   = set(FEATURES) - set(available)
    if missing:
        print(f"Warning: features not found and skipped: {missing}")

    X : pd.DataFrame= df[available].copy()
    y : pd.Series = df[TARGET].copy()
    """
    # Drop geometry from X if still present
    if "geometry" in X.columns:
        X = X.drop(columns=["geometry"])
    """
    # Encode 'hour' as integer if it is stored as string
    if "hour" in X.columns and X["hour"].dtype == object:
        X["hour"] = X["hour"].str.extract(r"(\d+)").astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        shuffle=True,
    )

    print(f"Train : {len(X_train)} | Test : {len(X_test)}")
    print(f"Features used : {X.columns.tolist()}")
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":

    merged = load_data(INPUT_PATH)
    X_train, X_test, y_train, y_test = train_val_test_split(merged)

    print("Data ready for modelling")
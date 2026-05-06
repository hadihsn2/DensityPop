"""
data_loader.py

- Opens all data sources
- Merges all datasets onto IRIS boundaries via code_iris
- Splits into train and test sets
"""

import pandas as pd
from pathlib import Path

INPUT_PATH: Path = Path("data/cleaned/data_cleaned_tagged.parquet")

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

GROUP_MAP = {
        "random": None,
        "dep": "nb_dep",
        "region": "name_reg"}

CRS = 2154
RANDOM_STATE = 42
TEST_SIZE = 0.3

def load_data_with_split(path: Path) -> pd.DataFrame:
    """Load dataset with precomputed splits"""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")
    print("Loading data ...")
    return pd.read_parquet(path)
    

def get_split(df: pd.DataFrame, mode: str) -> tuple[pd.DataFrame,
                                                        pd.DataFrame,
                                                        pd.Series,
                                                        pd.Series,
                                                        pd.Series,
                                                        pd.Series,
                                                        pd.Series|None]:
    """Return train/test based on selected split mode"""

    
    if mode not in GROUP_MAP:
        raise ValueError(f"Unknown mode {mode}")

    group_col = GROUP_MAP[mode]

    if group_col not in df.columns:
        raise KeyError(f"{group_col} not found in dataset")

    available = [col for col in FEATURES if col in df.columns]

    X: pd.DataFrame = df[available].copy()
    y: pd.Series = df["pop_density"].copy()
    ids: pd.Series = df["code_iris"].copy()

    # encode hour
    if "hour" in X.columns and X["hour"].dtype == object:
        X["hour"] = X["hour"].str.extract(r"(\d+)").astype(float)

    if mode == "random":
        from sklearn.model_selection import train_test_split

        X_train, X_test, y_train, y_test, id_train, id_test = train_test_split(
            X, y, ids,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            shuffle=True
        )
        groups = None

    else:
        split_col = f"split_{mode}"   # "split_region" or "split_dep"

        if split_col not in df.columns:
            raise KeyError(f"{split_col} not found in dataset")

        train_mask = df[split_col] == "train"
        test_mask  = df[split_col] == "test"

        X_train, X_test = X[train_mask], X[test_mask]
        y_train, y_test = y[train_mask], y[test_mask]
        id_train, id_test = ids[train_mask], ids[test_mask]

        groups = df.loc[train_mask, group_col]

    return X_train, X_test, y_train, y_test, id_train, id_test, groups



if __name__ == "__main__":

    merged = load_data_with_split(INPUT_PATH)
    X_train, X_test, y_train, y_test, ids_train, ids_test, groups = get_split(merged,mode="region")

    print("Data ready for modelling")
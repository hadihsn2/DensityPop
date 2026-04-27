"""
data_loader.py

- Opens all data sources 
- Merge the data within each IRIS boundary
- Split data into train, validation and test sets
"""

import geopandas as gpd
import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path


INPUTS_PATHS : list[Path] = [
    Path("data/cleaned/iris/iris_cleaned.gpkg"),
    Path("data/cleaned/iris/sirene_cleaned.gpkg"),
    Path("data/cleaned/topo/topo_cleaned.gpkg"),
    Path("data/cleaned/orange/orange_cleaned.gpkg"),
    Path("data/cleaned/bpe/bpe_cleaned.gpkg"),
    Path("data/cleaned/bpe/osm_cleaned.gpkg")
    ]

TARGET = "density"

FEATURES = [
    "code_iris",
    "nb_schools", 
    "nb_shops", 
    "nb_health", 
    "equip_score",
    "total_footprint_area",
    "total_building_area",
    "mean_height",
    "mean_nb_floors",
    "residential_ratio",
    "activity_ratio",
    "built_density",
    "admin_area_m2",
    "pop_stock",
    "hour",
    "density"
]
CRS = 2154

RANDOM_STATE = 42
TEST_SIZE = .3


def load_data(path : Path) -> gpd.GeoDataFrame :
    """Load the cleaned data"""
    if not path.exists():
        raise FileNotFoundError(f"{path.name} does not exist at {path}")
    print(f"Loading {path.name}\n")
    return gpd.read_file(path)
"""
def spatial_join_and_tag(
        iris: gpd.GeoDataFrame,
        gdf: gpd.GeoDataFrame,
        name: str) -> pd.DataFrame:
    """"""
    1. Intersection using geometries : add code_iris to each feature
    2. Groupby code_iris : mean of numeric features
    """"""


    EXCLUDE = {"ID", "NATURE", "code_iris" "geometry", "heure"}

    tagged = gpd.sjoin(
        left_df=gdf,
        right_df=iris[["code_iris", "geometry"]],
        how="left",
        predicate="intersects",
    ).drop(columns=["index_right"], errors="ignore")

    #print("head:", tagged.head())
    
    print(f"[{name}] after sjoin: {tagged.columns}")

    numeric_cols = [
        col for col in tagged.select_dtypes(include="number").columns
        if col not in EXCLUDE
    ]
    print(f"[{name}] added columns : {numeric_cols}")

    agg = (
        tagged.groupby("code_iris")[numeric_cols]
        .mean()
        .reset_index()
    )
    print(f"[{name}] after groupby : {len(agg)} rows")
    return agg
"""

def merge_data_with_iris(
        gdfs: list[gpd.GeoDataFrame],
        iris: gpd.GeoDataFrame,
        names: list[str]) -> gpd.GeoDataFrame:
    """Merge all aggregated datasets onto IRIS"""
    """
    iris_base = iris.to_crs(2154)[["code_iris", "geometry"]].copy()
    result = iris_base.copy()
    """
    iris_features = iris.to_crs(CRS).copy()

    for gdf, name in zip(gdfs, names):
        gdf = gdf.to_crs(CRS)
        """
        if name=="orange":
            gdf = gdf.rename(columns={"code_iris":"code_iris_orange"}).copy()
        agg = spatial_join_and_tag(iris_base, gdf, name)
        """
        df = gdf.drop(columns=["geometry"])
        iris_features = iris_features.join(df,on="code_iris", how="left")
        print(f"[{name}] final columns : {iris_features.columns.tolist()}\n")

    print(f"Final dataset : {len(iris_features)} IRIS, {iris_features.columns.tolist()} columns")
    return gpd.GeoDataFrame(iris_features)#.drop(columns="geometry"))

def train_val_test_split(
        df : gpd.GeoDataFrame) -> tuple[
            gpd.GeoDataFrame, 
            gpd.GeoDataFrame,
           pd.Series, 
           pd.Series]:
    """Splits merged IRIS with the other 
    datasets into train and test sets"""
    
    available_features = [col for col in FEATURES if col in df.columns]
    missing = set(FEATURES) - set(available_features)
    if missing:
        print(f"Warning: features not found and skipped: {missing}")

    if TARGET not in df.columns:
        raise KeyError(f"Target column '{TARGET}' not found in the dataframe")

    X = df[available_features]
    y = df[TARGET]

    # 70 / 30 split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, shuffle=True)

    print(f"Train: {len(X_train)}| test: {len(X_test)}")
    return X_train, X_test, y_train, y_test


if __name__=="__main__":
    
    iris_path = next((p for p in INPUTS_PATHS if "iris" in p.parts), None)
    if iris_path is None:
        raise FileNotFoundError("No IRIS file found in INPUTS_PATHS")

    other_paths = [p for p in INPUTS_PATHS if p != iris_path]

    iris = load_data(iris_path)
    data_list = [load_data(p) for p in other_paths]

    names = [p.parent.name for p in other_paths]

    merged = merge_data_with_iris(data_list, iris, names)
    X_train, X_test, y_train, y_test = train_val_test_split(merged)

    print("Data correctly splitted")



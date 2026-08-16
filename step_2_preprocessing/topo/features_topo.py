"""
features_topo.py
"""
from typing import List,Dict
from shapely.geometry import box
import geopandas as gpd
import pandas as pd
from pathlib import Path
import yaml
with open("config/svi_config.yaml", "r") as file:
    config = yaml.safe_load(file)

INPUT_PATH:Path = Path(config["preprocessing"]["topo"]["inter_path"])
OUTPUT_PATH = config["preprocessing"]["topo"]["inter_path_csv"]
DEPARTMENTS:List[int] = config["preprocessing"]["topo"]["departments"]
CRS = config["projection"]["crs"]
IRIS_INPUT_PATH = Path(config["preprocessing"]["iris"]["output_path"])
RESIDENTIAL_TYPE = config["preprocessing"]["topo"]["residential_type"]
ACTIVITY_TYPE = config["preprocessing"]["topo"]["activity_type"]

def load_topo(dep : int) -> gpd.GeoDataFrame :
    """Load the cleaned BD_TOPO dataset"""
    if dep==96:
        dep_str="R94"
    else :
        dep_str = str(dep)
    path = Path(str(INPUT_PATH).format(dep=dep_str))
    if not path.exists():
        raise FileNotFoundError(f"Bd_TOPO does not exist at {path}")
    print(f"Loading BD_TOPO from {path}\n")
    return gpd.read_parquet(path)

def load_iris(path : Path) -> gpd.GeoDataFrame :
    """Loads the IRIS with features"""
    if not path.exists():
        raise FileNotFoundError(f"IRIS doesn't exist at {path}")
    print(f"Loading IRIS with features from {path}\n")
    return gpd.read_parquet(path)

def filter_iris_by_dep(iris: gpd.GeoDataFrame,
                       topo: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Keep only IRIS intersecting the department's bounding box
    """
    topo = topo.to_crs(CRS)
    iris = iris.to_crs(CRS)
    total_bounds = topo.total_bounds
    department_extent = box(total_bounds[0],
                            total_bounds[1],
                            total_bounds[2],
                            total_bounds[3])
    iris_to_keep: gpd.GeoDataFrame = iris[iris.intersects(department_extent)].copy()
    print(f"{len(iris_to_keep)} IRIS kept")
    return iris_to_keep.reset_index(drop=True)

def build_iris_area(iris: gpd.GeoDataFrame) -> pd.DataFrame:
    df= iris[["zone_id"]].copy()
    df["area_m2"] = iris.geometry.area
    return df

def create_features(topo : gpd.GeoDataFrame, 
              iris : gpd.GeoDataFrame) -> pd.DataFrame :
    """
    1. Filter IRIS to department boundaries
    2. Aggregate features per IRIS
    """
    iris = filter_iris_by_dep(iris, topo)
    topo = topo.to_crs(CRS).copy()
    iris = iris.to_crs(CRS)
    iris_area:pd.DataFrame = build_iris_area(iris)
    iris_area = iris_area[iris_area["zone_id"].notna()].reset_index(drop=True)
    # Spatial join : add zone_id to each TOPO feature
    sjoin:gpd.GeoDataFrame = gpd.sjoin(
                                left_df=topo,
                                right_df=iris,
                                how="left",
                                predicate="within"
                            ).drop(columns=["index_right"], errors="ignore")
    # An existing building has at least one floor
    sjoin["nombre_d_etages"] = sjoin["nombre_d_etages"].fillna(1)
    # Create useful feature
    #sjoin["one_floor_area"] = sjoin.geometry.area
    sjoin["building_volume"] = sjoin["nombre_d_etages"] * sjoin.geometry.area
    aggregation = (
        sjoin
        .groupby(by="zone_id")
        .agg(#sum_footprint_areas = ("one_floor_area", "sum"),
            total_building_volume = ("building_volume",  "sum"),
            #mean_height = ("hauteur", "mean"),
            #mean_nb_floors = ("nombre_d_etages", "mean"),
            ).reset_index())

    aggregation = aggregation.merge(iris_area, on="zone_id", how="left")
    area = aggregation["area_m2"].replace(0, float("nan"))

    # Normalizing data to the IRIS boundaries
    #aggregation["total_footprint_area_density"] = aggregation["sum_footprint_areas"] / area
    aggregation["total_building_volume_density"]  = aggregation["total_building_volume"]  / area
    #aggregation["built_density"]                = aggregation["total_footprint_area"] / area

    # Count of TOPO type of building
    nature_counts:pd.DataFrame = (sjoin
                     .groupby(["zone_id","nature"])
                     .size()
                     .unstack(fill_value=0)
                     .reset_index())
    nature_counts:pd.DataFrame = nature_counts.merge(iris_area, on="zone_id", how="left")
    total:pd.Series = nature_counts.drop(columns=["zone_id", "area_m2"]).sum(axis=1).replace(0, 1)

    nature_counts["residential_ratio"] = (
        nature_counts.get(RESIDENTIAL_TYPE, 0) / total)

    nature_counts["activity_ratio"] = (
        nature_counts.get(ACTIVITY_TYPE, 0) / total)

    nature_counts = nature_counts[["residential_ratio", "activity_ratio", "zone_id"]].reset_index(drop=True)

    # Merging new features with iris
    iris_features:gpd.GeoDataFrame = iris.merge(aggregation, how="left", on="zone_id")
    iris_features = iris_features.merge(nature_counts, how="left", on="zone_id")
    iris_features = iris_features.fillna(0)

    """
    # Finally, computing the density of the built
    iris_features["built_density"] = (
        iris_features["total_footprint_area"] /
        iris_features.geometry.area.replace(0, float("nan"))
        )
    """
    # keep useful columns
    iris_features = iris_features[["zone_id",
        #"total_footprint_area_density",
        "total_building_volume_density",
        "residential_ratio",
        "activity_ratio",
        #"built_density"
        ]]
    return iris_features

def export_new_topo(dep: int, df : pd.DataFrame)-> None:
    """Export TOPO with features"""
    output_path = OUTPUT_PATH
    if dep==96:
        dep_str="R94"
    else :
        dep_str = str(dep).zfill(2)
    path : Path = Path(str(output_path).format(dep=dep_str))
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8",sep=",")
    print(f"New BD TOPO for dep {dep_str} exported to {output_path}")

if __name__=="__main__":
    iris = load_iris(IRIS_INPUT_PATH) 
    for dep in DEPARTMENTS :
        if dep==20:
            continue
        topo = load_topo(dep)
        topo_features_dep = create_features(topo, iris)
        export_new_topo(dep, topo_features_dep)




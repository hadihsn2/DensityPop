"""
features_topo.py

Creating features useful to density prediction :
- total_footprint_area_density  = sum(footprint) / area_iris
- total_building_area_density   = sum(nb_floors x footprint) / area_iris
- mean_height                   = mean(HAUTEUR) 
- mean_nb_floors                = mean(NB_ETAGES) 
- residential_ratio             = count(résidentiel) / count(*)
- activity_ratio                = count(activité) / count(*)
- built_density                 = sum(footprint) / area_iris
"""

import geopandas as gpd
import pandas as pd
from pathlib import Path

DEPARTEMENTS = list(range(1,96))
TOPO_INOUT_PATH : Path = Path("data/cleaned/topo")
IRIS_INPUT_PATH : Path = Path("data/cleaned/iris/iris_cleaned.gpkg")
CRS = 2154


def load_topo(dep : int) -> gpd.GeoDataFrame :
    """Load the cleaned BD_TOPO dataset"""
    dep_str = str(dep).zfill(2)
    path = TOPO_INOUT_PATH / f"topo_cleaned_{dep_str}.gpkg"
    if not path.exists():
        raise FileNotFoundError(f"Bd_TOPO does not exist at {path}")
    print(f"Loading BD_TOPO from {path}\n")
    return gpd.read_parquet(path)

def load_iris(path : Path) -> gpd.GeoDataFrame :
    """Loads the IRIS with features"""
    if not path.exists():
        raise FileNotFoundError(f"IRIS doesn't exist at {path}")
    print(f"Loading IRIS with features from {path}\n")
    return gpd.read_file(path, layer = "iris_cleaned")


def filter_iris_by_dep(iris: gpd.GeoDataFrame,
                       topo: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Keep only IRIS intersecting the department's bounding box
    """
    topo_proj = topo.to_crs(CRS)
    iris_proj = iris.to_crs(CRS)

    bbox = topo_proj.total_bounds  # (minx, miny, maxx, maxy)

    iris_dep = iris_proj.cx[bbox[0]:bbox[2], bbox[1]:bbox[3]].copy()

    print(f"IRIS filtered : {len(iris_dep)}/{len(iris)} kept for this department")
    return iris_dep

def build_iris_area(iris: gpd.GeoDataFrame) -> pd.DataFrame:
    """
    Returns a DataFrame with code_iris and admin_area_m2
    No index misalignment
    """
    df = iris[["code_iris"]].copy()
    df["admin_area_m2"] = iris.geometry.area
    return df

def create_features(topo : gpd.GeoDataFrame, 
              iris : gpd.GeoDataFrame) -> pd.DataFrame :
    """
    1. Filter IRIS to department boundaries
    2. Spatial join topo centroids -> IRIS
    3. Aggregate features per IRIS
    """

    iris = filter_iris_by_dep(iris, topo)
    topo = topo.to_crs(CRS).copy()
    iris = iris.to_crs(CRS)

    iris_area = build_iris_area(iris)
    topo["geometry"] = topo.geometry.centroid

    
    # Spatial join : add code_iris to each TOPO feature
    sjoin : gpd.GeoDataFrame = gpd.sjoin(
        left_df=topo,
        right_df=iris[["code_iris", "geometry"]],
        how="left",
        predicate="within"
    ).drop(columns=["index_right"], errors="ignore")

    # An existing building has at least one floor
    sjoin["nombre_d_etages"] = sjoin["nombre_d_etages"].fillna(1)

    # Create useful feature
    sjoin["one_floor_area"] = sjoin.geometry.area
    sjoin["building_area"] = sjoin["nombre_d_etages"] * sjoin["one_floor_area"]

    # Groupby code_iris
    aggregation = (
        sjoin
        .groupby(by="code_iris")
        .agg(
            total_footprint_area = ("one_floor_area", "sum"),
            total_building_area  = ("building_area",  "sum"),
            mean_height          = ("hauteur",         "mean"),
            mean_nb_floors       = ("nombre_d_etages", "mean"),
        )
        .reset_index()
    )

    aggregation = aggregation.merge(iris_area, on="code_iris", how="left")
    area = aggregation["admin_area_m2"].replace(0, float("nan"))

    # Normalizing data to the IRIS boundaries
    aggregation["total_footprint_area_density"] = aggregation["total_footprint_area"] / area
    aggregation["total_building_area_density"]  = aggregation["total_building_area"]  / area
    aggregation["built_density"]                = aggregation["total_footprint_area"] / area

    # Count of TOPO type of building
    nature_counts = (sjoin
                     .groupby(["code_iris","nature"])
                     .size()
                     .unstack(fill_value=0)
                     .reset_index()
                     )
    nature_counts = nature_counts.merge(iris_area, on="code_iris", how="left")
    total = nature_counts.drop(columns=["code_iris", "admin_area_m2"]).sum(axis=1).replace(0, 1)

    nature_counts["residential_ratio"] = (
        nature_counts.get("Indifférenciée", 0) / total)

    nature_counts["activity_ratio"] = (
        nature_counts.get("Industriel, agricole ou commercial", 0) / total)

    nature_counts = nature_counts[["residential_ratio", "activity_ratio", "code_iris"]].reset_index()

    # Merging new features with iris
    iris_features = iris.merge(aggregation, how="left", on="code_iris")
    iris_features = iris_features.merge(nature_counts, how="left", on="code_iris")
    iris_features = iris_features.fillna(0)

    # Finally, computing the density of the built
    iris_features["built_density"] = (
        iris_features["total_footprint_area"] /
        iris_features.geometry.area.replace(0, float("nan"))
        )

    # keep useful columns
    iris_features = iris_features[["code_iris",
        "total_footprint_area_density",
        "total_building_area_density",
        "mean_height",
        "mean_nb_floors",
        "residential_ratio",
        "activity_ratio",
        "built_density"]]
    

    return iris_features

def export_new_topo(dep: int, df : pd.DataFrame)-> None:
    """Export TOPO with features"""
    output_path = TOPO_INOUT_PATH
    dep_str = str(dep).zfill(2)
    path : Path = output_path / f"topo_cleaned_{dep_str}.gpkg"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, compression="brotli")
    print(f"New BD TOPO for dep {dep_str} exported to {output_path}")


if __name__=="__main__":
    iris = load_iris(IRIS_INPUT_PATH) 

    for dep in DEPARTEMENTS :
        if dep==20:
            continue
        topo = load_topo(dep)

        topo_features_dep = create_features(topo, iris)
        export_new_topo(dep, topo_features_dep)




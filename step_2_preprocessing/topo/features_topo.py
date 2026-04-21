"""
features_topo.py

Creating features useful to density prediction :
- total_footprint_area = base area of a building
- total_building_area  = sum(NB_ETAGES × one_floor_area) per IRIS : volume capacity
- residential_ratio    = count(NATURE=="Indifférenciée") / count(*) : proportion of residential area
- activity_ratio       = count(NATURE=="Industriel, agricole ou commercial") / count(*) : proportion of economic activity
- mean_height          = mean(HAUTEUR) per IRIS : urban verticality
- built_density        = sum(one_floor_area) / area_iris_m2  : ration of occupied 
"""

import geopandas as gpd
from pathlib import Path

DEPARTEMENTS = list(range(1,96))
TOPO_INOUT_PATH : Path = Path("data/cleaned/topo")
IRIS_INPUT_PATH : Path = Path("data/cleaned/iris/iris_cleaned.gpkg")
CRS = 2154


def load_topo(dep : int) -> gpd.GeoDataFrame :
    """Load the cleaned BD_TOPO dataset"""
    dep_str = str(dep).zfill(3)
    path = TOPO_INOUT_PATH / f"topo_cleaned_{dep_str}.gpkg"
    if not path.exists():
        raise FileNotFoundError(f"Bd_TOPO does not exist at {path}")
    print(f"Loading BD_TOPO from {path}\n")
    return gpd.read_file(path)

def load_iris(path : Path) -> gpd.GeoDataFrame :
    """Loads the IRIS with features"""
    if not path.exists():
        raise FileNotFoundError(f"IRIS doesn't exist at {path}")
    print(f"Loading IRIS with features from {path}\n")
    return gpd.read_file(path, layer = "iris_cleaned")

def create_features(topo : gpd.GeoDataFrame, 
              iris : gpd.GeoDataFrame) -> gpd.GeoDataFrame :
    """
    1. Intersection using geometries : add code_iris to each feature
    2. Groupby code_iris : mean of numeric features
    """

    topo["geometry"] = topo.geometry.centroid

    topo = topo.to_crs(CRS)
    iris = iris.to_crs(CRS)

    # Spatial join : add code_iris to each TOPO feature
    sjoin : gpd.GeoDataFrame = gpd.sjoin(
        left_df=topo,
        right_df=iris[["code_iris", "geometry"]],
        how="left",
        predicate="within"
    ).drop(columns=["index_right"], errors="ignore")

    # An existing building has at least one floor
    sjoin["NB_ETAGES"] = sjoin["NB_ETAGES"].fillna(1)

    # Create useful feature
    sjoin["one_floor_area"] = sjoin.geometry.area
    sjoin["building_area"] = sjoin["NB_ETAGES"] * sjoin["one_floor_area"]

    # Groupby code_iris
    aggregation = (
        sjoin
        .groupby(by="code_iris")
        .agg({
            "one_floor_area": "sum",
            "building_area": "sum",
            "HAUTEUR": "mean",
            "NB_ETAGES": "mean"
        })
        .rename(columns={
            "one_floor_area": "total_footprint_area",
            "building_area": "total_building_area",
            "HAUTEUR": "mean_height",
            "NB_ETAGES": "mean_nb_etages"
        })
        .reset_index()
    )

    # Count of TOPO type of building
    nature_counts = sjoin.groupby(["code_iris","NATURE"]).size().unstack(fill_value=0)
    total = nature_counts.sum(axis=1).replace(0,1)
    nature_counts["residential_ratio"] = (
        nature_counts.get("Indifférenciée", 0) / total)

    nature_counts["activity_ratio"] = (
        nature_counts.get("Industriel, agricole ou commercial", 0) / total)   

    # Merging new features with iris
    iris_features = iris.merge(aggregation, how="left", on="code_iris")
    iris_features = iris_features.merge(nature_counts, how="left", on="code_iris")
    iris_features = iris_features.fillna(0)

    # Finally, computing the density of the built
    iris_features["built_density"] = (
        iris_features["total_footprint_area"] /
        iris_features["area_iris_m2"]
        )

    return iris_features

def export_new_topo(dep: int, gdf : gpd.GeoDataFrame)-> None:
    """Export TOPO with features"""
    output_path = TOPO_INOUT_PATH
    dep_str = str(dep).zfill(3)
    path : Path = output_path / f"topo_cleaned_{dep_str}.gpkg"
    path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(path, driver="GPKG")
    print(f"New BD TOPO for dep {dep_str} exported to {output_path}")


if __name__=="__main__":
    for dep in DEPARTEMENTS :
        topo = load_topo(dep)
        iris = load_iris(IRIS_INPUT_PATH)

        topo_features_dep = create_features(topo, iris)
        export_new_topo(dep, topo_features_dep)




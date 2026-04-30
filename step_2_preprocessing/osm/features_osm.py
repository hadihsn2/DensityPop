"""
features_osm.py

Processes OSM IRIS by IRIS 

POIs:
- poi_density : count(POI) / area_iris
- nb_restaurants_density : count(restaurant, cafe, bar) / area_iris
- nb_transports_density : count(transport nodes) / area_iris
- nb_leisure_density  : count(leisure) / area_iris

Roads:
- road_length_density : sum(road length m) / area_iris
- primary_road_ratio  : primary length / total length  
- connectivity        : nb_intersections / area_iris  
"""

import geopandas as gpd
import pandas as pd
import numpy as np
from pathlib import Path

POIS_PATH = Path("data/cleaned/osm/pois_cleaned.gpkg")
ROADS_PATH = Path("data/cleaned/osm/roads_cleaned.gpkg")
OUTPUT_PATH : Path = Path("data/cleaned/osm/osm_cleaned.parquet")
IRIS_INPUT_PATH : Path = Path("data/cleaned/iris/iris_cleaned.gpkg")
CRS=2154


RESTAURANT_TAGS = ["restaurant", "cafe", "bar", "fast_food", "pub", 
                   "biergarten", "food_court"]
TRANSPORT_TAGS  = ["bus_stop", "bus_station", "station", "halt",
                   "tram_stop", "subway_entrance", "ferry_terminal", "taxi"]
LEISURE_TAGS    = ["park", "playground", "theatre", "cinema", 
                   "arts_centre", "community_centre"]

PRIMARY_HIGHWAY = ["motorway", "trunk", "primary", "secondary",
                   "motorway_link", "trunk_link", "primary_link", "secondary_link"]


def load(path: Path) -> gpd.GeoDataFrame:
    """Loads a GeoDataFrame"""
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    print(f"Loading {path.stem}...")
    return gpd.read_file(path).to_crs(CRS)


def compute_intersections(roads_gdf: gpd.GeoDataFrame) -> int:
    """Count road intersections via shared endpoints."""
    if roads_gdf.empty:
        return 0
    endpoint_counts: dict = {}
    for geom in roads_gdf.geometry:
        if geom is None:
            continue
        parts = [geom] if geom.geom_type == "LineString" else (
            list(geom.geoms) if geom.geom_type == "MultiLineString" else []
        )
        for part in parts:
            coords = list(part.coords)
            if len(coords) < 2:
                continue
            for pt in [coords[0], coords[-1]]:
                endpoint_counts[pt] = endpoint_counts.get(pt, 0) + 1
    return sum(1 for c in endpoint_counts.values() if c > 1)


def features_for_iris(
        iris_row: pd.Series,
        pois: gpd.GeoDataFrame,
        roads: gpd.GeoDataFrame) -> dict:
    """
    Compute all OSM features for a single IRIS
    """

    geom    = iris_row.geometry
    area_m2 = geom.area if geom.area > 0 else np.nan
    code    = iris_row["code_iris"]

    # Spatial filter in memory
    pois_in  = pois[pois.geometry.within(geom)].copy()
    roads_in = roads[roads.geometry.intersects(geom)].copy()

    if not roads_in.empty:
        roads_in = gpd.clip(roads_in, geom)
        roads_in["length_m"] = roads_in.geometry.length

    # ── POI features ─────────────────────
    nb_poi = len(pois_in)

    amenity_col = next(
        (c for c in ["amenity", "shop", "leisure", "tourism", "public_transport"]
         if c in pois_in.columns), None
    )

    def count_tags(series: pd.Series, tags: list) -> int:
        return int(series.isin(tags).sum()) if series is not None else 0

    nb_restaurants = 0
    nb_transports  = 0
    nb_leisure     = 0

    if amenity_col and not pois_in.empty:
        nb_restaurants = count_tags(pois_in.get("amenity", pd.Series(dtype=str)), RESTAURANT_TAGS)
        nb_transports  = count_tags(pois_in.get(amenity_col, pd.Series(dtype=str)), TRANSPORT_TAGS)
        nb_leisure     = count_tags(pois_in.get("leisure", pd.Series(dtype=str)), LEISURE_TAGS)

    poi_density            = nb_poi / area_m2
    nb_restaurants_density = nb_restaurants / area_m2
    nb_transports_density  = nb_transports  / area_m2
    nb_leisure_density     = nb_leisure / area_m2

    # ── Road features ─────────────────────────────────────────
    road_length_total = roads_in["length_m"].sum() if not roads_in.empty else 0.0
    highway_col       = next((c for c in ["highway", "fclass"] if c in roads_in.columns), None)

    if highway_col and not roads_in.empty:
        primary_length    = roads_in[roads_in[highway_col].isin(PRIMARY_HIGHWAY)]["length_m"].sum()
        primary_road_ratio = primary_length / road_length_total if road_length_total > 0 else 0.0
    else:
        primary_road_ratio = 0.0

    road_length_density = road_length_total / area_m2

    roads_gdf_in = gpd.GeoDataFrame(roads_in, geometry="geometry", crs=CRS)
    n_intersect  = compute_intersections(roads_gdf_in)
    connectivity = n_intersect / area_m2

    return {
        "code_iris":             code,
        "poi_density":           poi_density,
        "nb_restaurants_density": nb_restaurants_density,
        "nb_transports_density":  nb_transports_density,
        "nb_leisure_density":     nb_leisure_density,
        "road_length_density":   road_length_density,   
        "primary_road_ratio":    primary_road_ratio,    
        "connectivity":          connectivity,  
    }


def create_features(
        pois:  gpd.GeoDataFrame,
        roads: gpd.GeoDataFrame,
        iris:  gpd.GeoDataFrame) -> pd.DataFrame:
    """
    Iterate over each IRIS, compute features, accumulate, merge
    """

    records = []
    n = len(iris)

    for i, (_, row) in enumerate(iris.iterrows()):
        if i % 50 == 0:
            print(f"Processing IRIS {i+1}/{n}...")
        records.append(features_for_iris(row, pois, roads))

    features_df  = pd.DataFrame(records)
    iris_features = iris.merge(features_df, on="code_iris", how="left")

    fill_cols = [c for c in features_df.columns if c != "code_iris"]
    iris_features[fill_cols] = iris_features[fill_cols].fillna(0)

    iris_features = iris_features.drop(columns=["geometry"]).copy()
    print(f"OSM features done : {len(iris_features)} IRIS, {iris_features.shape[1]} columns")
    return iris_features


def export_features(df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, compression="brotli")
    print(f"OSM features exported to {output_path}")


if __name__ == "__main__":
    iris  = load(IRIS_INPUT_PATH)
    pois  = load(POIS_PATH)
    roads = load(ROADS_PATH)

    iris_with_features = create_features(pois, roads, iris)
    export_features(iris_with_features, OUTPUT_PATH)
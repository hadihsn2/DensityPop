"""
features_osm.py

Processes OSM IRIS by IRIS 

POIs:
- poi_density    : count(POI) / area_iris (m2)
- nb_restaurants    : count(amenity in [restaurant, cafe, bar])
- nb_transports    : count(public_transport or bus_stop or station)
- nb_leisure    : count(leisure or sport or park)

Roads:
- road_length_total : sum(road length in m) per IRIS
- primary_road_ratio: sum(highway primary|secondary) / sum(total length)
- connectivity     : nb_intersections / area_iris -> walkability proxy
"""

import geopandas as gpd
import pandas as pd
import numpy as np
from pathlib import Path

POIS_PATH = Path("data/cleaned/osm/pois_cleaned.gpkg")
ROADS_PATH = Path("data/cleaned/osm/roads_cleaned.gpkg")
OUTPUT_PATH : Path = Path("data/cleaned/osm/osm_cleaned.gpkg")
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
    """
    Count road intersections via shared endpoints
    Handles : LineString and MultiLineString geometries
    """
    if roads_gdf.empty:
        return 0

    endpoint_counts: dict = {}

    for geom in roads_gdf.geometry:
        if geom is None:
            continue
        # LineString -> list with 1 element
        # MultiLineString -> list with N LineStrings
        if geom.geom_type == "LineString":
            parts = [geom]
        elif geom.geom_type == "MultiLineString":
            parts = list(geom.geoms)   # .geoms iterates on sub-geometries
        else:
            continue

        for part in parts:
            coords = list(part.coords)
            if len(coords) < 2:
                continue
            for pt in [coords[0], coords[-1]]:
                endpoint_counts[pt] = endpoint_counts.get(pt, 0) + 1

    return sum(1 for count in endpoint_counts.values() if count > 1)


def features_for_iris(
        iris_row: pd.Series,
        pois: gpd.GeoDataFrame,
        roads: gpd.GeoDataFrame) -> dict:
    """
    Compute all OSM features for a single IRIS
    Filters POIs and roads spatially using the IRIS geometry
    Returns a dict of feature values
    """

    geom     = iris_row.geometry
    area_m2  = geom.area
    code     = iris_row["code_iris"]

    # Spatial filter in memory 
    pois_in  = pois[pois.geometry.within(geom)].copy()
    roads_in = roads[roads.geometry.intersects(geom)].copy()

    # Clip roads to avoid cross-boundary length overcount
    if not roads_in.empty:
        roads_in = gpd.clip(roads_in, geom)
        roads_in["length_m"] = roads_in.geometry.length

    # ── POI features ──────────────────────────────────────────
    nb_poi = len(pois_in)
    poi_density = nb_poi / area_m2 if area_m2 > 0 else np.nan

    # Detect which column holds the amenity tag
    amenity_col = next(
        (c for c in ["amenity", "shop", "leisure", "tourism", "public_transport"]
         if c in pois_in.columns), None
    )

    def count_tags(col_values: pd.Series, tags: list) -> int:
        return col_values.isin(tags).sum() if col_values is not None else 0

    nb_restaurants = 0
    nb_transports  = 0
    nb_leisure     = 0

    if amenity_col and not pois_in.empty:
        nb_restaurants = count_tags(pois_in["amenity"],          RESTAURANT_TAGS) if "amenity" in pois_in.columns else 0
        nb_transports  = count_tags(pois_in[amenity_col],        TRANSPORT_TAGS)
        nb_leisure     = count_tags(pois_in.get("leisure", pd.Series(dtype=str)), LEISURE_TAGS)

    # ── Road features ─────────────────────────────────────────
    road_length_total  = roads_in["length_m"].sum() if not roads_in.empty else 0.0
    highway_col        = next((c for c in ["highway", "fclass"] if c in roads_in.columns), None)

    if highway_col and not roads_in.empty:
        primary_length     = roads_in[roads_in[highway_col].isin(PRIMARY_HIGHWAY)]["length_m"].sum()
        primary_road_ratio = primary_length / road_length_total if road_length_total > 0 else 0.0
    else:
        primary_road_ratio = 0.0

    roads_gdf_in = gpd.GeoDataFrame(roads_in, geometry="geometry", crs=CRS)
    n_intersect  = compute_intersections(roads_gdf_in)
    connectivity = n_intersect / area_m2 if area_m2 > 0 else np.nan

    return {
        "code_iris":          code,
        "nb_poi":             nb_poi,
        "poi_density":        poi_density,
        "nb_restaurants":     nb_restaurants,
        "nb_transports":      nb_transports,
        "nb_leisure":         nb_leisure,
        "road_length_total":  road_length_total,
        "primary_road_ratio": primary_road_ratio,
        "connectivity":       connectivity,
    }


def create_features(
        pois:  gpd.GeoDataFrame,
        roads: gpd.GeoDataFrame,
        iris:  gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Iterate over each IRIS, compute features, accumulate, merge
    """

    records = []
    n = len(iris)

    for i, (_, row) in enumerate(iris.iterrows()):
        if i % 50 == 0:
            print(f"Processing IRIS {i+1}/{n}...")
        records.append(features_for_iris(row, pois, roads))

    features_df = pd.DataFrame(records)

    iris_features = iris.merge(features_df, on="code_iris", how="left")

    fill_cols = ["nb_poi", "poi_density", "nb_restaurants", "nb_transports",
                 "nb_leisure", "road_length_total", "primary_road_ratio", "connectivity"]
    fill_cols = [c for c in fill_cols if c in iris_features.columns]
    iris_features[fill_cols] = iris_features[fill_cols].fillna(0)

    print(f"\nOSM features done : {len(iris_features)} IRIS, {iris_features.shape[1]} columns")
    return iris_features


def export_features(gdf: gpd.GeoDataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(output_path, driver="GPKG")
    print(f"OSM features exported to {output_path}")


if __name__ == "__main__":
    iris  = load(IRIS_INPUT_PATH)
    pois  = load(POIS_PATH)
    roads = load(ROADS_PATH)

    iris_with_features = create_features(pois, roads, iris)
    export_features(iris_with_features, OUTPUT_PATH)
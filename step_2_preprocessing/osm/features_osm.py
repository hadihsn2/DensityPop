"""
features_osm.py

Processes OSM IRIS by IRIS 
"""
from typing import List, Sequence
import geopandas as gpd
import pandas as pd
import numpy as np
from pathlib import Path
from shapely.geometry import LineString, MultiLineString, Polygon
import yaml
with open("config/svi_config.yaml", "r") as file:
    config = yaml.safe_load(file)

POIS_PATH = Path(config["preprocessing"]["osm"]["output_path_pois"])
ROADS_PATH = Path(config["preprocessing"]["osm"]["output_path_roads"])
OUTPUT_PATH : Path = Path(config["preprocessing"]["osm"]["output_path"])
IRIS_INPUT_PATH : Path = Path(config["preprocessing"]["iris"]["output_path"])
CRS = config["projection"]["crs"]
RESTAURANT_TAGS = config["preprocessing"]["osm"]["restaurant_tags"]
TRANSPORT_TAGS = config["preprocessing"]["osm"]["transport_tags"]
LEISURE_TAGS = config["preprocessing"]["osm"]["leisure_tags"]
PRIMARY_HIGHWAY = config["preprocessing"]["osm"]["highway_tags"]

def load(path: Path) -> gpd.GeoDataFrame:
    """Loads a GeoDataFrame"""
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    print(f"Loading {path.stem}...")
    return gpd.read_parquet(path).to_crs(CRS)

def compute_intersections(roads_gdf: gpd.GeoDataFrame,) -> int:
    """Count road intersections via shared endpoints"""
    if roads_gdf.empty:
        return 0
    endpoint_counts: dict[tuple[float, float], int] = {}
    for index in range(len(roads_gdf)):
        row: pd.Series = roads_gdf.iloc[index]
        geom: LineString | MultiLineString = row.geometry
        if geom is None or geom.is_empty:
            continue
        if isinstance(geom, LineString):
            parts: list[LineString] = [geom]
        elif isinstance(geom, MultiLineString):
            parts: list[LineString] = list(geom.geoms)
        else:
            continue
        for part in parts:
            coords:list[tuple[float, ...]] = list(part.coords)
            if len(coords) < 2:
                continue
            start_pt: tuple[float, float] = (coords[0][0],coords[0][1])
            end_pt: tuple[float, float] = (coords[-1][0],coords[-1][1])
            endpoint_counts[start_pt] = endpoint_counts.get(start_pt, 0) + 1
            endpoint_counts[end_pt] = endpoint_counts.get(end_pt, 0) + 1
    return sum(count > 1 for count in endpoint_counts.values())

def count_tags(series: pd.Series, tags: List[str]) -> int:
    if series.empty:
        return 0
    return int(series.isin(tags).sum()) if series is not None else 0

def features_for_iris(
        iris_row: pd.Series,
        pois: gpd.GeoDataFrame,
        roads: gpd.GeoDataFrame) -> dict:
    """
    Compute all OSM features for a single IRIS
    """

    geom    = iris_row.geometry
    area_m2 = geom.area if geom.area > 0 else np.nan
    code    = iris_row["zone_id"]

    # Spatial filter 
    possible_pois_idx: np.ndarray = pois.sindex.query(geom,predicate="within")
    pois_in: gpd.GeoDataFrame = pois.iloc[possible_pois_idx]
    roads_in = roads[roads.geometry.intersects(geom)].copy()

    if not roads_in.empty:
        roads_in = gpd.clip(roads_in, geom)
        roads_in["length_m"] = roads_in.geometry.length

    # ── POI features ─────────────────────
    nb_poi = len(pois_in)

    amenity_col = next(
        (c for c in ["amenity", "shop", "leisure", "tourism", "public_transport"]
         if c in pois_in.columns), None)
    
    nb_restaurants = 0
    nb_transports  = 0
    nb_leisure     = 0

    if amenity_col and not pois_in.empty:
        nb_restaurants = count_tags(pois_in.get("amenity", pd.Series(dtype=str)), RESTAURANT_TAGS)
        nb_transports: int = count_tags(pois_in.get("amenity", pd.Series(dtype=str)),TRANSPORT_TAGS,) + count_tags(pois_in.get("public_transport", pd.Series(dtype=str)),TRANSPORT_TAGS)
        nb_leisure     = count_tags(pois_in.get("leisure", pd.Series(dtype=str)), LEISURE_TAGS)

    poi_density            = nb_poi / area_m2
    nb_restaurants_density = nb_restaurants / area_m2
    nb_transports_density  = nb_transports  / area_m2
    nb_leisure_density     = nb_leisure / area_m2

    # ── Road features ─────────────────────────────────────────
    road_length_total = roads_in["length_m"].sum() if not roads_in.empty else 0.0
    highway_col       = next((c for c in ["highway", "fclass"] if c in roads_in.columns), None)

    if highway_col and not roads_in.empty:
        mask: pd.Series = roads_in[highway_col].isin(PRIMARY_HIGHWAY)
        primary_length: float = roads_in.loc[mask,"length_m"].sum()
        primary_road_ratio = primary_length / road_length_total if road_length_total > 0 else 0.0
    else:
        primary_road_ratio = 0.0

    road_length_density = road_length_total / area_m2

    n_intersect  = compute_intersections(roads_in)
    connectivity = n_intersect / area_m2

    result: dict[str, float | str] = { 
        "zone_id":             code,
        "poi_density":           poi_density,
        "nb_restaurants_density": nb_restaurants_density,
        "nb_transports_density":  nb_transports_density,
        "nb_leisure_density":     nb_leisure_density,
        "road_length_density":   road_length_density,   
        "primary_road_ratio":    primary_road_ratio,    
        "connectivity":          connectivity,  
    }
    return result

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
    iris_features = iris.merge(features_df, on="zone_id", how="left")

    fill_cols = [c for c in features_df.columns if c != "zone_id"]
    iris_features[fill_cols] = iris_features[fill_cols].fillna(0)

    iris_features = iris_features.drop(columns=["geometry"]).copy()
    print(f"OSM features done : {len(iris_features)} IRIS, {iris_features.shape[1]} columns")
    return iris_features

def export_features(df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, compression="brotli")
    print(f"OSM features exported to {output_path}")

if __name__ == "__main__":
    iris:gpd.GeoDataFrame  = load(IRIS_INPUT_PATH)
    pois  = load(POIS_PATH)
    roads = load(ROADS_PATH)

    iris_with_features = create_features(pois, roads, iris)
    export_features(iris_with_features, OUTPUT_PATH)
"""
clean_osm.py

OSM cleaning using column and bbox filtering at read time
"""
from typing import List, Dict
import geopandas as gpd
from pathlib import Path
import yaml
with open("config/svi_config.yaml", "r") as file:
    config = yaml.safe_load(file)

INPUT_PATH_POIS:Path = Path(config["preprocessing"]["osm"]["input_path_pois"])
INPUT_PATH_ROADS:Path = Path(config["preprocessing"]["osm"]["input_path_roads"])
IRIS_PATH  = Path(config["preprocessing"]["iris"]["output_path"])
OUTPUT_PATH_POIS = Path(config["preprocessing"]["osm"]["output_path_pois"])
OUTPUT_PATH_ROADS = Path(config["preprocessing"]["osm"]["output_path_roads"])
CRS = config["projection"]["crs"]
POIS_COLS:List[str]  = config["preprocessing"]["osm"]["columns_of_interest_pois"]
ROADS_COLS:List[str]  = config["preprocessing"]["osm"]["columns_of_interest_roads"]
AMENITY_KEEP = config["preprocessing"]["osm"]["pois_keep"]
"""
HIGHWAY_KEEP = config["preprocessing"]["osm"]["roads_keep"]
"""


def load_iris_bbox(iris_path: Path) -> tuple:
    """
    Returns the bounding box of the IRIS layer in WGS84 (EPSG:4326)
    """
    iris = gpd.read_parquet(iris_path).to_crs(4326)
    return tuple(iris.total_bounds)  # (minx, miny, maxx, maxy)

def load_pois(input_path: Path, bbox: tuple) -> gpd.GeoDataFrame:
    """
    Load POIs with:
    - bbox filter at read time (pyogrio)
    - columns filter at read time 
    """
    if not input_path.exists():
        raise FileNotFoundError(f"POIs not found at {input_path}")
    print("Loading POIs (bbox + column filter)...")

    gdf = gpd.read_file(
        input_path,
        bbox=bbox, # spatial filter 
        columns=POIS_COLS, # column filter 
        engine="pyogrio")
    print(f"POIs loaded : {len(gdf)} rows, {gdf.shape[1]} columns")
    return gdf

def load_roads(input_path: Path, bbox: tuple) -> gpd.GeoDataFrame:
    """Load roads with bbox and column filter at read time"""
    if not input_path.exists():
        raise FileNotFoundError(f"Roads not found at {input_path}")
    print("Loading roads (bbox + column filter)...")

    gdf = gpd.read_file(
        input_path,
        bbox=bbox,
        columns=ROADS_COLS,
        engine="pyogrio")
    print(f"Roads loaded : {len(gdf)} rows, {gdf.shape[1]} columns")
    return gdf

def clean_pois(pois: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Clean POIs and keep only meaningful features"""

    pois = pois.to_crs(CRS).copy()

    # Keep right geometries
    initial_len = len(pois)
    pois = pois[pois.geometry.notnull() & pois.geometry.is_valid]

    # Keep POIs with a least 1 tag
    tag_cols = [c for c in ["amenity","shop","leisure","tourism","public_transport"]
                if c in pois.columns]
    pois = pois[pois[tag_cols].notna().any(axis=1)]

    # Keep shop/leisure/tourism amenties
    if "amenity" in pois.columns:
        amenity_mask = pois["amenity"].notna() & pois["amenity"].isin(AMENITY_KEEP)
        pois = pois[amenity_mask]

    dropped = initial_len - len(pois)
    print(f"POIs cleaned : {len(pois)} kept, {dropped} dropped")
    return pois.reset_index(drop=True)


def clean_roads(roads: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Clean roads and keep only drivable/walkable highway types."""

    roads = roads.to_crs(CRS).copy()

    initial_len = len(roads)
    roads = roads[roads.geometry.notnull() & roads.geometry.is_valid]
    roads = roads[roads["highway"].notna()]
    #roads = roads[roads["highway"].isin(HIGHWAY_KEEP)]

    dropped = initial_len - len(roads)
    print(f"Roads cleaned : {len(roads)} kept, {dropped} dropped")
    return roads.reset_index(drop=True)


def export(gdf: gpd.GeoDataFrame, output_path:Path) -> None:
    """Export a GeoDataFrame to GeoPackage"""
    path = output_path
    path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_parquet(path,compression="brotli")
    print(f"Saved to {path}")

if __name__ == "__main__":
    bbox = load_iris_bbox(IRIS_PATH)
    print(f"Study area bbox (WGS84): {bbox}")

    pois  = load_pois(INPUT_PATH_POIS, bbox)
    roads = load_roads(INPUT_PATH_ROADS, bbox)

    pois_clean  = clean_pois(pois)
    roads_clean = clean_roads(roads)

    export(pois_clean,OUTPUT_PATH_POIS)
    export(roads_clean,OUTPUT_PATH_ROADS)
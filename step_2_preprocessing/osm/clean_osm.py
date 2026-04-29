"""
clean_osm.py

OSM cleaning using column and bbox filtering at read time
"""

import geopandas as gpd
from pathlib import Path

POIS_PATH  = Path("data/raw/osm/pois.gpkg")
ROADS_PATH = Path("data/raw/osm/roads.gpkg")
IRIS_PATH  = Path("data/cleaned/iris/iris_cleaned.gpkg")
OUTPUT_PATH = Path("data/cleaned/osm")
CRS = 2154

POIS_COLS  = ["amenity", "shop", "leisure", "tourism", "public_transport", "geometry"]
ROADS_COLS = ["highway", "geometry"]


AMENITY_KEEP = [
    # Restaurants
    "restaurant", "cafe", "bar", "fast_food", "pub", "biergarten", "food_court",
    # Education
    "school", "university", "college", "kindergarten", "library", "driving_school",
    # Health
    "hospital", "clinic", "pharmacy", "doctors", "dentist", "veterinary",
    # Transportation
    "bus_station", "ferry_terminal", "taxi", "fuel",
    # Services
    "bank", "post_office", "police", "fire_station", "townhall",
    # Entertainment
    "theatre", "cinema", "nightclub", "arts_centre", "community_centre",
    "place_of_worship"
]
"""
HIGHWAY_KEEP = [
    "motorway", "trunk", "primary", "secondary", "tertiary",
    "residential", "living_street", "pedestrian", "cycleway",
    "motorway_link", "trunk_link", "primary_link", "secondary_link"]
"""

def load_iris_bbox(iris_path: Path) -> tuple:
    """
    Returns the bounding box of the IRIS layer in WGS84 (EPSG:4326)
    Used to spatially filter OSM data at read time -> huge memory saving
    """
    iris = gpd.read_file(iris_path).to_crs(4326)
    return tuple(iris.total_bounds)  # (minx, miny, maxx, maxy)


def load_pois(input_path: Path, bbox: tuple) -> gpd.GeoDataFrame:
    """
    Load POIs with:
    - bbox filter at read time (pyogrio) -> only features in the study area
    - columns filter at read time -> drops the 5500 useless OSM tag columns
    """
    if not input_path.exists():
        raise FileNotFoundError(f"POIs not found at {input_path}")
    print("Loading POIs (bbox + column filter)...")

    gdf = gpd.read_file(
        input_path,
        bbox=bbox,                          # spatial filter -> reduce rows
        columns=POIS_COLS,                  # column filter -> remove unuseful columns
        engine="pyogrio",                  
    )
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
        engine="pyogrio",
    )
    print(f"Roads loaded : {len(gdf)} rows, {gdf.shape[1]} columns")
    return gdf


def clean_pois(pois: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Clean POIs and keep only meaningful features"""

    pois = pois.to_crs(CRS).copy()

    # Keep right geometries
    initial_len = len(pois)
    pois = pois[pois.geometry.notnull() & pois.geometry.is_valid]

    # Keep POIs with a least 1 tag
    tag_cols = [c for c in ["amenity", "shop", "leisure", "tourism", "public_transport"]
                if c in pois.columns]
    pois = pois[pois[tag_cols].notna().any(axis=1)]

    # Keep shop/leisure/tourism amenties
    if "amenity" in pois.columns:
        amenity_mask = pois["amenity"].isna() | pois["amenity"].isin(AMENITY_KEEP)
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


def export(gdf: gpd.GeoDataFrame, filename: str) -> None:
    """Export a GeoDataFrame to GeoPackage"""
    path = OUTPUT_PATH / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(path, driver="GPKG")
    print(f"Saved to {path}")


if __name__ == "__main__":
    bbox = load_iris_bbox(IRIS_PATH)
    print(f"Study area bbox (WGS84): {bbox}")

    pois  = load_pois(POIS_PATH, bbox)
    roads = load_roads(ROADS_PATH, bbox)

    pois_clean  = clean_pois(pois)
    roads_clean = clean_roads(roads)

    export(pois_clean,  "pois_cleaned.gpkg")
    export(roads_clean, "roads_cleaned.gpkg")
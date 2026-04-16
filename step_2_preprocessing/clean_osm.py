"""
clean_osm.py

Cleans OSM dataset
Layers available : 
- 'points' 
- 'lines'
- 'multilinestrings'
- 'multipolygons'
- 'other_relations'

"""
import geopandas as gpd
from pathlib import Path


POIS_PATH = Path("data/raw/osm/pois.osm.pbf")
ROADS_PATH = Path("data/raw/osm/roads.osm.pbf")



############################## POIs ##############################
pois = gpd.read_file(POIS_PATH)







############################## ROADs ##############################
roads = gpd.read_file(POIS_PATH)


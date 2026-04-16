"""
get_osm.py

Downloads an OSM file containing all needed POIs in France

Tool used : 
- osmium
- a .pbf file
"""
import subprocess

subprocess.run([
    "osmium",
    "tags-filter",
    "france-latest.osm.pbf",
    "nwr/amenity",
    "-o",
    "pois.osm.pbf"
])

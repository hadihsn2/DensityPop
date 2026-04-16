"""
get_osm.py

Downloads an OSM file containing all needed POIs in France

Tool used : 
- osmium : CLI tool
- a osm.pbf file
"""
import subprocess
import os

#os.chdir("..")
os.chdir("data/raw/osm")



subprocess.run([
    "osmium",
    "tags-filter",
    "france-latest.osm.pbf",
    "nwr/amenity",
    "-o",
    "pois.osm.pbf"
])

subprocess.run([
    "osmium",
    "tags-filter",
    "france-latest.osm.pbf",
    "nw/highway",
    "-o",
    "pois.osm.pbf"
])

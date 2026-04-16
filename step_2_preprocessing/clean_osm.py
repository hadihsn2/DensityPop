"""
clean_osm.py

Cleans OSM dataset
"""

from pyrosm import OSM

osm = OSM("france-latest.osm.pbf")

pois = osm.get_pois()
roads = osm.get_network()
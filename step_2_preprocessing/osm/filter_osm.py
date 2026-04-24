"""
filter_osm.py

Convert .geojson to .gpkg using ogr2ogr
"""

import subprocess


####### POIs #######
def pois_subprocess()->None:
    """Runs POIs subprocess to convert from geojson to gpkg"""
    subprocess.run([
        "ogr2ogr",
        "-f",
        "GPKG",
        "pois.gpkg", 
        "pois.geojson", 
        "-select",
        str("amenity,shop,leisure,tourism,public_transport")
    ])



####### ROADs #######
def roads_subprocess()->None:
    """Runs ROADs subprocess to convert from geojson to gpkg"""
    subprocess.run([
        "ogr2ogr",
        "-f",
        "GPKG",
        "roads.gpkg",
        "roads.geojson",
        "-select",
        str("highway")
    ])


if __name__=="__main__":
    pois_subprocess()
    roads_subprocess()

"""
filter_osm.py

Convert .geojson to .gpkg using ogr2ogr
"""
from typing import List, Dict
import subprocess
from pathlib import Path
import yaml
with open("config/svi_config.yaml", "r") as file:
    config = yaml.safe_load(file)

INPUT_PATH_BASE:Path = Path(config["acquisition"]["osm"]["output_path"])
INPUT_PATH_POIS:Path = INPUT_PATH_BASE / Path(config["acquisition"]["osm"]["pois_output"])
INPUT_PATH_ROADS:Path = INPUT_PATH_BASE / Path(config["acquisition"]["osm"]["roads_output"])
OUTPUT_PATH_POIS:Path = Path(config["acquisition"]["osm"]["pois_output_gpkg"])
OUTPUT_PATH_ROADS:Path = Path(config["acquisition"]["osm"]["roads_output_gpkg"])
FILTER_POIS:List[str] = config["acquisition"]["osm"]["pois_filter_columns"]
FILTER_ROADS:List[str] = config["acquisition"]["osm"]["roads_filter_columns"]

####### POIs #######
def pois_subprocess()->None:
    """Runs POIs subprocess to convert from geojson to gpkg"""
    subprocess.run([
        "ogr2ogr",
        "-f",
        "GPKG",
        str(OUTPUT_PATH_POIS), 
        str(INPUT_PATH_POIS), 
        "-select",
        *FILTER_POIS
    ])



####### ROADs #######
def roads_subprocess()->None:
    """Runs ROADs subprocess to convert from geojson to gpkg"""
    subprocess.run([
        "ogr2ogr",
        "-f",
        "GPKG",
        str(OUTPUT_PATH_POIS),
        str(INPUT_PATH_POIS),
        "-select",
        *FILTER_ROADS
    ])


if __name__=="__main__":
    pois_subprocess()
    roads_subprocess()

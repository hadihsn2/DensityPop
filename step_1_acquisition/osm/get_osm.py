"""
get_osm.py

Downloads an OSM file containing all needed POIs and ROADs in France

Tool used : 
- osmium : CLI tool -> filters and exports to a .geojson file
- a osm.pbf file from GEOFABRIK
"""
import subprocess
import os
from typing import List
import requests
from pathlib import Path
import yaml
with open("config/svi_config.yaml", "r") as file:
    config = yaml.safe_load(file)

URL = config["acquisition"]["osm"]["url"]
OUTPUT_PATH = config["acquisition"]["osm"]["output_path"]
CHUNK_SIZE  = config["acquisition"]["osm"]["chunk_size"]
BASE_FILENAME  = config["acquisition"]["osm"]["base_filename"]
POIS_FILTER_LIST:List[str] = config["acquisition"]["osm"]["pois_filter"]
ROADS_FILTER:str = config["acquisition"]["osm"]["roads_filter"]
POIS_FILTERED_PATH:str = config["acquisition"]["osm"]["pois_filtered"]
ROADS_FILTERED_PATH:str = config["acquisition"]["osm"]["roads_filtered"]
POIS_PATH:str = config["acquisition"]["osm"]["pois_output"]
ROADS_PATH:str = config["acquisition"]["osm"]["roads_output"]
FILES_TO_REMOVE:List[str] = config["acquisition"]["osm"]["remove_files"]

#################### 1st step : download the dataset
def download_osm(url: str, output_path: Path) -> None:
    """
    Downloads OSM for France
    File ~ 100 MB -> using stream
    """
    output_path.mkdir(parents=True, exist_ok=True)
    dest = output_path / BASE_FILENAME
    if dest.exists():
        print(f"OSM dataset already on disk at {dest}")
        return
    print(f"Downloading OSM from {url} ...")
    response = requests.get(url, stream=True)
    if response.status_code != 200:
        raise ConnectionError(f"HTTP {response.status_code} for {url}")
    total = int(response.headers.get("content-length", 0))
    downloaded = 0
    with open(dest, "wb") as f:
        for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
            if chunk :
                f.write(chunk)
                downloaded+=len(chunk)
                if total:
                    pct = downloaded / total * 100
                    print(f"\r  {pct:.1f}% ({downloaded / 1e6:.0f} / {total / 1e6:.0f} MB)", end="")
    print(f"\nOSM saved to {dest} ({downloaded / 1e6:.1f} MB)")

#################### 2nd step : extract POIs and ROADs
##### POIs #####
def run_pois_subprocesses()->None:
    """Runs POIs subprocesses"""
    subprocess.run([
        "osmium",
        "tags-filter",
        BASE_FILENAME,
        *POIS_FILTER_LIST,
        "-o",
        POIS_FILTERED_PATH])
    
    subprocess.run([
            "osmium",
            "export",
            "pois_filtered.pbf",
            "-o",
            POIS_PATH])

##### ROADs #####
def run_roads_subprocesses()->None:
    """Runs ROADs subprocesses"""
    subprocess.run([
        "osmium",
        "tags-filter",
        BASE_FILENAME,
        ROADS_FILTER,
        "-o",
        ROADS_FILTERED_PATH])

    subprocess.run([
        "osmium",
        "export",
        "roads_filtered.pbf",
        "-o",
        ROADS_PATH])

def remove_unuseful_files(files_list:List[str])->None:
    """Removes unuseful files"""
    for file_path in files_list:
        local_path:Path = Path(OUTPUT_PATH) / file_path
        os.remove(local_path)
    print("All unuseful files deleted")

if __name__=="__main__":
    download_osm(URL, Path(OUTPUT_PATH))
    run_pois_subprocesses()
    run_roads_subprocesses()
    remove_unuseful_files(FILES_TO_REMOVE)


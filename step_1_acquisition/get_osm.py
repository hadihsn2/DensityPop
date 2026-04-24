"""
get_osm.py

Downloads an OSM file containing all needed POIs and ROADs in France

Tool used : 
- osmium : CLI tool -> filters and exports to a .geojson file
- a osm.pbf file from GEOFABRIK
"""
import subprocess
import requests
from pathlib import Path

#################### 1st step : download the dataset
URL = "https://download.geofabrik.de/europe/france-latest.osm.pbf"
OUTPUT_PATH = Path("data/raw/osm")

CHUNK_SIZE  = 1024 * 1024  # 1 MB, streaming mandatory here


def download_osm(url: str, output_path: Path) -> None:
    """
    Downloads OSM for France
    File ~ 100 MB -> using stream
    """

    output_path.mkdir(parents=True, exist_ok=True)
    dest = output_path / "france.osm.pbf"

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
        "france.osm.pbf",
        "n/amenity",
        "n/shop",
        "n/leisure",
        "n/tourism",
        "n/public_transport",
        "-o",
        "pois_filtered.pbf"
    ])

    subprocess.run([
        "osmium",
        "export",
        "pois_filtered.pbf",
        "-o",
        "pois.geojson"
    ])

##### ROADs #####
def run_roads_subprocesses()->None:
    """Runs ROADs subprocesses"""
    subprocess.run([
        "osmium",
        "tags-filter",
        "france.osm.pbf",
        "w/highway=primary,secondary,tertiary,residential",
        "-o",
        "roads_filtered.pbf"
    ])

    subprocess.run([
        "osmium",
        "export",
        "roads_filtered.pbf",
        "-o",
        "roads.geojson"
    ])


if __name__=="__main__":
    download_osm(URL, OUTPUT_PATH)
    run_pois_subprocesses()
    run_roads_subprocesses()


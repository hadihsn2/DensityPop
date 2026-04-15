"""
get_bd_topo.py

Data acquisition of BD TOPO for all metropolitan French departments
"""

from pathlib import Path
import requests


DEPARTEMENTS : list[int] = list(range(1,96,1))
BASE_URL = "https://data.cquest.org/ign/bdtopo/BDTOPO_3-5_2025-12-15"
OUTPUT_PATH = Path("data/raw/bd_topo")

def creating_url(number:int) -> str :
    """Creates a string path for bd_topo dowloading files"""
    if number<1 or number>95:
        raise ValueError(f"{number} : this number is outside Metropolitan France")
    dep_str = str(number).zfill(2)
    filename = f"BDTOPO_3-5_TOUSTHEMES_GPKG_LAMB93_D0{dep_str}_2025-12-15.7z"
    return f"{BASE_URL}/{filename}"

def download_topo(output_path: Path) -> None:
    """Download BD TOPO for all departments and save to disk"""
    output_path.mkdir(parents=True, exist_ok=True)

    for n in DEPARTEMENTS:
        dep_str = str(n).zfill(2)
        dest    = output_path / f"bd_topo_D0{dep_str}.7z"

        if dest.exists():
            print(f"[{dep_str}] Already on disk, skipping")
            continue

        url = creating_url(n)
        print(f"[{dep_str}] Downloading...")

        try:
            response = requests.get(url)
            if response.status_code != 200:
                raise ConnectionError(f"HTTP {response.status_code} for {url}")
            
            dest.write_bytes(response.content)  
            print(f"[{dep_str}] Saved to {dest} ({len(response.content) / 1e6:.1f} MB)")

        except ConnectionError as e:
            print(f"[{dep_str}] Failed : {e}")
            if dest.exists():
                dest.unlink()

if __name__=="__main__":
    download_topo(OUTPUT_PATH)
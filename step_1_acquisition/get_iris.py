"""
get_iris.py

Data acquisition of IRIS for all metropolitan French departments
"""

from pathlib import Path
import requests

URL = "https://data.cquest.org/ign/iris_ge/IRIS-GE_3-0__GPKG_LAMB93_FXX_2025-01-01.7z"
OUTPUT_PATH = Path("data/raw/iris")

def download_iris(url: str, output_path : Path) -> None :
    """Downloads IRIS datasets"""
    output_path.mkdir(parents=True, exist_ok=True)

    destination = output_path / f"iris_france_metropolitaine.7z"
    try :
        if destination.exists() :
            print("IRIS file already exists")
            return 

        response = requests.get(url)
        if response.status_code != 200 :
            raise ConnectionError(f"HTTP {response.status_code} for {url}")
        
        destination.write_bytes(response.content)
        print(f"IRIS saved to {destination} ({len(response.content) / 1e6:.1f} MB)")

    except ConnectionError as e:
        print(f"Connection Failed : {e}")

if __name__=="__main__":
    download_iris(URL, OUTPUT_PATH)
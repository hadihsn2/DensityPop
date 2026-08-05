"""
get_iris.py

Data acquisition of IRIS for all metropolitan French departments
"""

from pathlib import Path
import requests
import zipfile
import yaml
with open("config/svi_config.yaml", "r") as file:
    config = yaml.safe_load(file)

URL = config["acquisition"]["iris"]["url"]
OUTPUT_PATH = config["acquisition"]["iris"]["output_dir"]
CHUNK_SIZE  = config["acquisition"]["iris"]["chunk_size"]
ZIP_PATH = config["acquisition"]["iris"]["archive_name"]

def download_iris(url: str, archive_name:str, output_path : Path) -> None :
    """Downloads IRIS datasets"""
    output_path.mkdir(parents=True, exist_ok=True)
    destination = output_path / archive_name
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

def unzip_file(zip_path:Path, extract_to: Path) -> None:
    """Unzipes SIRENE stock file"""
    extract_to.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)
    print(f"Extracted to {extract_to}")

if __name__=="__main__":
    download_iris(URL, ZIP_PATH, OUTPUT_PATH)
    iris_output_path:Path = Path(OUTPUT_PATH) / ZIP_PATH
    unzip_file(iris_output_path, Path(OUTPUT_PATH))
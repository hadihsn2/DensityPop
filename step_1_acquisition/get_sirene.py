"""
get_sirene.py

Downloads the full SIRET stock file from data.gouv.fr (no API key needed), for 
all france
"""
import os
import requests
from pathlib import Path
import zipfile
import yaml
with open("config/svi_config.yaml", "r") as file:
    config = yaml.safe_load(file)

URL = config["acquisition"]["sirene"]["url"]
OUTPUT_PATH = config["acquisition"]["sirene"]["output_dir"]
CHUNK_SIZE  = config["acquisition"]["sirene"]["chunk_size"]
FILENAME  = config["acquisition"]["sirene"]["filename"]
ZIP_PATH = config["acquisition"]["sirene"]["archive_name"]

def download_siret_stock(url: str, zip_path:str, output_path: Path) -> None:
    """
    Downloads the full SIRET stock file (all France)
    Uses streaming because the file is >1 GB
    """
    output_path.mkdir(parents=True, exist_ok=True)
    dest:Path = output_path / zip_path
    if dest.exists():
        print(f"SIRET stock already on disk at {dest}")
        return
    print(f"Downloading SIRET stock from {url} ...")
    response = requests.get(url, stream=True)
    if response.status_code != 200:
        raise ConnectionError(f"HTTP {response.status_code} for {url}")
    total = int(response.headers.get("content-length", 0))
    downloaded = 0
    with open(dest, "wb") as f:
        for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
            if chunk:
                f.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = downloaded / total * 100
                    print(f"\r  {pct:.1f}% ({downloaded / 1e6:.0f} / {total / 1e6:.0f} MB)", end="")
    print(f"\nSIRET stock saved to {dest} ({downloaded / 1e6:.1f} MB)")

def unzip_file(zip_path:Path, extract_to: Path) -> None:
    """Unzipes SIRET stock file"""
    extract_to.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)
    print(f"Extracted to {extract_to}")
    
if __name__ == "__main__":
    download_siret_stock(URL, ZIP_PATH, Path(OUTPUT_PATH))
    sirene_output_path:Path = Path(OUTPUT_PATH) / Path(ZIP_PATH)
    unzip_file(sirene_output_path, Path(OUTPUT_PATH))
    os.rename(sirene_output_path,FILENAME)

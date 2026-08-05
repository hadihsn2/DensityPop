"""
get_topo.py

Data acquisition of BD TOPO for all metropolitan French departments
"""

from pathlib import Path
from typing import List
import os
import py7zr
import requests
import yaml
with open("config/svi_config.yaml", "r") as file:
    config = yaml.safe_load(file)

BASE_URL = config["acquisition"]["topo"]["url"]
OUTPUT_PATH = config["acquisition"]["topo"]["output_path"]
CHUNK_SIZE  = config["acquisitiorequestsn"]["topo"]["chunk_size"]
ZIP_PATH:str = config["acquisition"]["topo"]["archive_name"]
FILENAME:str = config["acquisition"]["topo"]["filename"]
ZIP_PATH_CORSE:str = config["acquisition"]["topo"]["archive_name_corse"]
FILENAME_CORSE:str = config["acquisition"]["topo"]["filename_corse"]
DEPARTMENTS:List[int] = config["acquisition"]["topo"]["departments"]

def creating_url(number:int) -> str :
    """Creates a string path for bd_topo dowloading files"""
    if number<1 or number>96:
        raise ValueError(f"{number} : this number is outside Metropolitan France")
    elif number == 96:
        dep_str = "R94"
        filename = ZIP_PATH
    else : 
        dep_str = str(number).zfill(2)
        filename = ZIP_PATH.format(dep=dep_str)
    return f"{BASE_URL}/{filename}"

def download_topo(output_path: Path) -> None:
    """Download BD TOPO for all departments and save to disk"""
    output_path.mkdir(parents=True, exist_ok=True)
    for n in DEPARTMENTS:
        if n == 20 :
            continue
        if n<96:
            dep_str = str(n).zfill(2)
            dest = output_path / FILENAME.format(dep=dep_str)
        else: 
            dep_str = "R94"
            dest = output_path / FILENAME_CORSE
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
            continue

def extract_remove_7z(dep : int) -> None :
    """Extract a .7z archive"""
    if dep<1 or dep>96:
            raise ValueError(f"{dep} : this department is outside Metropolitan France")
    elif dep == 96:
        archive_path:Path = Path(OUTPUT_PATH) / FILENAME_CORSE
        extract_to:Path = Path(OUTPUT_PATH)
    else:
        dep_str = str(dep).zfill(2)
        archive_path:Path = Path(OUTPUT_PATH) / FILENAME.format(dep=dep_str)
        extract_to:Path = Path(OUTPUT_PATH)
    if not archive_path.exists():
        print(f"{archive_path.name} not found")
        return
    extract_to.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {archive_path.name}...")
    with py7zr.SevenZipFile(archive_path, mode="r") as archive:
        archive.extractall(extract_to)
    """
    if extract_to.exists() and any(extract_to.iterdir()):
        print(f"{dep_str} extraction finished")
        #os.remove(archive_path)
    else :
        return 
    """

if __name__=="__main__":
    download_topo(Path(OUTPUT_PATH))
    for dep in DEPARTMENTS:
        extract_remove_7z(dep)
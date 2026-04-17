"""
extract_topo.py

Extracts BD TOPO
"""

import os
import py7zr
from pathlib import Path


DEPARTEMENTS = list(range(1,96))
INOUT_PATH = Path("data/raw/topo")

def extract_remove_7z(dep : int) -> None :
    """Extract a .7z archive"""
    dep_str = str(dep).zfill(3)
    archive_path : Path = INOUT_PATH / f"bd_topo_D0{dep_str}.7z"
    extract_to : Path = INOUT_PATH / f"topo_D0{dep_str}"

    if not archive_path.exists():
        raise FileNotFoundError(f"{archive_path} not found")
    
    extract_to.mkdir(parents=True, exist_ok=True)

    print(f"Extracting {archive_path.name}...")

    with py7zr.SevenZipFile(archive_path, mode="r") as archive:
        archive.extractall(extract_to)
    
    os.remove(archive_path)

if __name__=="__main__":
    for dep in DEPARTEMENTS:
        extract_remove_7z(dep)



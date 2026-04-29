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
    dep_str = str(dep).zfill(2)
    archive_path : Path = INOUT_PATH / f"bd_topo_D0{dep_str}.7z"
    extract_to : Path = INOUT_PATH / f"topo_D0{dep_str}"

    if not archive_path.exists():
        raise FileNotFoundError(f"{archive_path.name} not found")
    
    extract_to.mkdir(parents=True, exist_ok=True)


    print(f"Extracting {archive_path.name}...")

    with py7zr.SevenZipFile(archive_path, mode="r") as archive:
        archive.extractall(extract_to)

    if extract_to.exists() and any(extract_to.iterdir()):
        print(f"{dep_str} extraction finished")
        os.remove(archive_path)
    
    else :
        return 
    

if __name__=="__main__":
    for dep in DEPARTEMENTS:
        if dep==20:
            continue
        extract_remove_7z(dep)



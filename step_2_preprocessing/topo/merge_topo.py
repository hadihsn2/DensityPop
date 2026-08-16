"""
merge_topo.py

Merges all topo_cleaned_{departements}.py
"""
from typing import List,Dict
import pandas as pd
from pathlib import Path
import yaml
with open("config/svi_config.yaml", "r") as file:
    config = yaml.safe_load(file)

INPUT_PATH:Path = Path(config["preprocessing"]["topo"]["inter_path_csv"])
OUTPUT_PATH = Path(config["preprocessing"]["topo"]["output_path"])
DEPARTMENTS:List[int] = config["preprocessing"]["topo"]["departments"]
CRS = config["projection"]["crs"]

def load_topo(dep : int) -> pd.DataFrame :
    """Load the cleaned BD_TOPO with features"""
    if dep==96:
        dep_str = "R94"
    else:
        dep_str = str(dep).zfill(2)
    path:Path = Path(str(INPUT_PATH).format(dep=dep_str))
    if not path.exists():
        raise FileNotFoundError(f"Bd_TOPO does not exist at {path}")
    print(f"Loading BD_TOPO from {path}\n")
    return pd.read_csv(path)

def merge_all() -> pd.DataFrame :
    dfs = []
    for dep in DEPARTMENTS:
        if dep==20:
            continue
        df = load_topo(dep)
        if df is not None:
            dfs.append(df)
    if not dfs:
        raise ValueError("No department files found to merge")
    merged = pd.DataFrame(pd.concat(dfs, ignore_index=True))
    
    # Remove IRIS that appear in multiple departments (border IRIS)
    # Keep the first occurrence
    merged = merged.drop_duplicates(subset="zone_id", keep="first")

    print(f"Merged : {len(merged)} IRIS total")
    return merged

def export(df: pd.DataFrame) -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUTPUT_PATH, compression="brotli")
    print(f"Merged file saved to {OUTPUT_PATH}")

if __name__ == "__main__":
    merged = merge_all()
    export(merged)
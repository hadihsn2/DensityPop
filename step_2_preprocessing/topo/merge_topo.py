"""
merge_topo.py

Merges all topo_cleaned_{departements}.py
"""

import pandas as pd
from pathlib import Path


DEPARTEMENTS = list(range(1,96))
INPUT_PATH = Path("data/cleaned/topo")
OUTPUT_PATH = Path("data/cleaned/topo/topo_cleaned.parquet")

def load_topo(dep : int) -> pd.DataFrame :
    """Load the cleaned BD_TOPO with features"""
    dep_str = str(dep).zfill(2)
    path = INPUT_PATH / f"topo_cleaned_{dep_str}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Bd_TOPO does not exist at {path}")
    print(f"Loading BD_TOPO from {path}\n")
    return pd.read_parquet(path)

def merge_all() -> pd.DataFrame :
    dfs = []

    for dep in DEPARTEMENTS:
        if dep==20:
            continue
        df = load_topo(dep)
        if df is not None:
            dfs.append(df)
    if not dfs:
        raise ValueError("No department files found to merge.")

    merged = pd.DataFrame(pd.concat(dfs, ignore_index=True))
    
    # Remove IRIS that appear in multiple departments (border IRIS)
    # Keep the first occurrence
    merged = merged.drop_duplicates(subset="code_iris", keep="first")

    print(f"Merged : {len(merged)} IRIS total")
    return merged

def export(df: pd.DataFrame) -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUTPUT_PATH, compression="brotli")
    print(f"Merged file saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    merged = merge_all()
    export(merged)
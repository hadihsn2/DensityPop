"""
get_bpe.py

Downloads BPE for all France
"""

import requests
from pathlib import Path

BPE_URL = "https://www.insee.fr/fr/statistiques/fichier/8217525/BPE24.parquet"

OUTPUT_PATH = Path("data/raw/bpe")
CHUNK_SIZE  = 1024 * 1024  # 1 MB, streaming mandatory here

def download_bpe(url: str, output_path: Path) -> None:
    """
    Downloads BPE Stock
    File ~ 100 MB -> using stream
    """

    output_path.mkdir(parents=True, exist_ok=True)
    dest = output_path / "bpe.parquet"

    if dest.exists():
        print(f"BPE stock already on disk at {dest}")
        return
    
    print(f"Downloading BPE stock from {url} ...")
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
    print(f"\nBPE stock saved to {dest} ({downloaded / 1e6:.1f} MB)")

if __name__=="__main__":
    download_bpe(BPE_URL, OUTPUT_PATH)

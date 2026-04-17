"""
run_preprocessing.py

Run all preprocessing scripts in order
"""

import subprocess
import sys
from pathlib import Path

SCRIPTS : list[Path] = [
    Path("step_2_preprocessing/clean_iris.py"),
    Path("step_2_preprocessing/features_iris.py"),
    Path("step_2_preprocessing/clean_topo.py"),
    Path("step_2_preprocessing/clean_sirene.py"),
    Path("step_2_preprocessing/clean_bpe.py"),
    Path("step_2_preprocessing/clean_osm.py"),
    Path("step_2_preprocessing/clean_orange.py")
]

def run_script(script : Path) -> None :
    """Runs scripts in a subprocess"""
    print(f"\n--- Running {script.name} ---")
    result = subprocess.run(
        [sys.executable, str(script)],
        check=True
    )


if __name__=="__main__":
    for script in SCRIPTS :
        if not script.exists() :
            print(f"Script not found, skipping: {script}")
            continue
        run_script(script)
        print("\nAll preprocessing scripts completed")

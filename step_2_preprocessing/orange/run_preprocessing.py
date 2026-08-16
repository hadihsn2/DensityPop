"""
run_preprocessing.py

Run all preprocessing scripts in order
"""

import subprocess
import sys
from pathlib import Path

SCRIPTS : list[Path] = [
    #Path("step_2_preprocessing/iris/clean_iris.py"),
    #Path("step_2_preprocessing/iris/features_iris.py"),
    #Path("step_2_preprocessing/topo/extract_topo.py"),
    #Path("step_2_preprocessing/topo/clean_topo.py"),
    #Path("step_2_preprocessing/topo/features_topo.py"),
    #Path("step_2_preprocessing/topo/merge_topo.py"),
    #Path("step_2_preprocessing/sirene/clean_sirene.py"),
    #Path("step_2_preprocessing/sirene/features_sirene.py")
    #Path("step_2_preprocessing/bpe/clean_bpe.py"),
    #Path("step_2_preprocessing/bpe/features_bpe.py"),
    #Path("step_2_preprocessing/osm/filter_osm.py"),
    #Path("step_2_preprocessing/osm/clean_osm.py"),
    #Path("step_2_preprocessing/osm/features_osm.py"),
    Path("step_2_preprocessing/orange/clean_orange_per_day.py"),
    #Path("step_2_preprocessing/merge_data.py")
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

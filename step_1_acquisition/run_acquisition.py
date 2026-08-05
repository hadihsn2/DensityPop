"""
run_acquisition.py

Run all acquisition scripts in order
"""

import subprocess
import sys
from pathlib import Path

SCRIPTS : list[Path] = [
    #Path("step_1_acquisition/get_topo.py"),
    #Path("step_1_acquisition/get_iris.py"),
    #Path("step_1_acquisition/get_bpe.py"),
    #Path("step_1_acquisition/get_sirene.py"),
    #Path("step_1_acquisition/osm/get_osm.py"),
    #Path("step_1_acquisition/osm/filter_osm.py"),
    #Path("step_1_acquisition/get_svi.py")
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
        print("\nAll acquisition scripts completed")

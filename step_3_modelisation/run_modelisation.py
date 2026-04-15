"""
run_modelisation.py


"""

import subprocess
import sys
from pathlib import Path


SCRIPTS : list[Path] = [
    Path("step_3_modelisation/random_forest.py"),
    Path("step_3_modelisation/xgboost.py"),
    #Path("step_3_modelisation/lightgbm.py")
]

def run_script(script : Path) -> None : 
    """Runs in a subprocess the prediction part"""
    print(f"\n--- Running {script.name} ---")
    resultat = subprocess.run([sys.executable, str(script)], check=True)


if __name__=="__main__":
    for script in SCRIPTS :
        if not script.exists() :
            print(f"Script not found, skipping: {script}")
            continue
        run_script(script)
        print("\nAll preprocessing scripts completed")
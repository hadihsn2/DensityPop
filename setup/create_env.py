"""
create_env.py
- Create a virtual environment
- Install all requirements from requirements.txt
"""

import platform #system environment
import subprocess # run child processus
import sys # interacting with the python environment
from pathlib import Path # dealing with paths

"""
Global variables
"""
VENV_DIR = Path(".venv")

def get_venv_executables() -> dict:
    """Return pip and python executable paths depending on the OS"""
    if platform.system() == "Windows":
        return {
            "pip" : VENV_DIR / "Scripts" / "pip.exe",
            "python" : VENV_DIR / "Scripts" / "python.exe"
        }
    return {
        "pip" : VENV_DIR / "bin" / "pip",
        "python" : VENV_DIR / "bin" / "python",
    }

def create_venv() -> None:
    """Create a virtual environment in VENV_DIR"""

    print(f"Creating a new virtual environment in {VENV_DIR}/...\n")
    subprocess.run([sys.executable, "-m", "venv", str(VENV_DIR)], check=True)
    print("Virtual envrionment created\n")

def install_requirements():
    """Install packages from requirements.txt into the virtual environment"""
    requirements_file = Path("requirements.txt")
    if not requirements_file.exists():
        print("Requirements.txt not found. Skipping installation")
        return
    
    pip = get_venv_executables()["pip"]
    print("Installing requirements...\n")
    subprocess.run([str(pip), "install", "-r", str(requirements_file)], check=True)
    print("Requirements installed\n")


if __name__=="__main__":
    create_venv()
    install_requirements()
    print("Environment ready")
    print(f"To activate manually: ", end="")

    if platform.system() == "Windows":
        print(r".venv\Scripts\activate") # raw string to correctly interpret backslashes
    else:
        print("source .venv/bin/activate")    



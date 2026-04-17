"""
clean_sirene.py

Cleans SIRENE (SIRET) dataset
"""

import geopandas as gpd
import pandas as pd
import zipfile 
from pathlib import Path

INOUT_PATH = Path("data/raw/sirene/StockEtablissement_utf8")
OUTPUT_PATH = Path("data/cleaned/sirene/sirene_cleaned.gpkg")
CRS = 2154

def unzip() -> None:
    """Extacts SIRENE"""

    input_path = INOUT_PATH / ".zip"
    output_path = INOUT_PATH.parent

    if not input_path.exists():
        raise FileNotFoundError(f"SIRENE not found at {input_path}")
    
    with zipfile.ZipFile(input_path, "r") as file: 
        file.extractall(output_path)


def load_sirene() -> gpd.GeoDataFrame:
    """Loads SIRENE (SIRET) DataFrame"""

    path = INOUT_PATH / ".csv" 

    if not path.exists():
        raise FileNotFoundError(f"SIRENE(SIRET) not found at {path}")
    
    df : pd.DataFrame = pd.read_csv("path")

    gdf= gpd.GeoDataFrame(df, 
                          geometry=gpd.points_from_xy(
                              df.coordonneeLambertAbscisseEtablissement, 
                              df.coordonneeLambertOrdonneeEtablissement), 
                          crs=CRS
                          )

    return gdf
    
def clean_sirene() -> gpd.GeoDataFrame :
    """Cleans SIRENE(SIRET)"""
    







if __name__=="__main__":
    unzip()
    gdf_sirene = load_sirene()



    

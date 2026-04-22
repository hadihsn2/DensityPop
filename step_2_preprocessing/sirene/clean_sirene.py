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
COLUMNS_OF_INTEREST = ["activitePrincipaleEtablissement",
                       "siret",
                       "trancheEffectifsEtablissement",
                       "coordonneeLambertAbscisseEtablissement",
                       "coordonneeLambertOrdonneeEtablissement",
                       "etatAdministratifEtablissement"]
CRS = 2154
WORKERS_MAP = {
    "00": 0, # -> 0 workers in this company
    "01": 1.5, # -> 1 or 2 workers
    "02": 4,
    "03": 7.5,
    "11": 15,
    "12": 35,
    "21": 75,
    "22": 150,
    "31": 300,
    "32": 750,
    "41": 1500,
    "42": 3500,
    "51": 7500
    }

def unzip() -> None:
    """Extacts SIRENE"""

    zip_path = Path(str(INOUT_PATH) + ".zip")
    csv_path = Path(str(INOUT_PATH) + ".csv")
    output_path = INOUT_PATH.parent

    if not zip_path.exists():
        raise FileNotFoundError(f"SIRENE not found at {zip_path}")
    
    if csv_path.exists():
        print("Already unzipped")
        return

    with zipfile.ZipFile(zip_path, "r") as file: 
        file.extractall(output_path)


def load_sirene() -> gpd.GeoDataFrame:
    """Loads SIRENE (SIRET) DataFrame"""

    path = Path(str(INOUT_PATH) + ".csv") 

    if not path.exists():
        raise FileNotFoundError(f"SIRENE(SIRET) not found at {path}")
    
    df : pd.DataFrame = pd.read_csv(path, usecols=["activitePrincipaleEtablissement",
                                                   "siret",
                                                   "trancheEffectifsEtablissement",
                                                   "coordonneeLambertAbscisseEtablissement",
                                                   "coordonneeLambertOrdonneeEtablissement",
                                                   "etatAdministratifEtablissement"])

    # Removing null coordinates
    df = df.dropna(subset=[
        "coordonneeLambertAbscisseEtablissement",
        "coordonneeLambertOrdonneeEtablissement"
    ])

    gdf= gpd.GeoDataFrame(df, 
                          geometry=gpd.points_from_xy(
                              df.coordonneeLambertAbscisseEtablissement, 
                              df.coordonneeLambertOrdonneeEtablissement), 
                          crs=CRS
                          )
    gdf = gdf.set_crs(CRS, allow_override=True)

    return gdf
    
def clean_sirene(gdf : gpd.GeoDataFrame) -> gpd.GeoDataFrame :
    """Cleans SIRENE(SIRET)"""
    cols = [c for c in COLUMNS_OF_INTEREST if c in gdf.columns]
    missing = set(COLUMNS_OF_INTEREST) - set(cols)
    if missing :
        print(f"Warning : columns not found and skipped {missing}") 
    
    # Reprojection
    gdf_clean : gpd.GeoDataFrame = gdf[cols].copy().to_crs(CRS) 

    # Only still active companies
    gdf_clean = gdf_clean[gdf_clean["etatAdministratifEtablissement"] == "A"]

    gdf_clean["estimated_workers"] = gdf_clean["trancheEffectifsEtablissement"].map(WORKERS_MAP).fillna(0)

    return gdf_clean

def export_sirene(gdf : gpd.GeoDataFrame) -> None:
    """Exports cleaned SIRENE"""
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(OUTPUT_PATH, driver="GPKG")
    print(f"SIRENE export to {OUTPUT_PATH}")


if __name__=="__main__":
    unzip()
    gdf_sirene = load_sirene()
    cleaned = clean_sirene(gdf_sirene)
    export_sirene(cleaned)



    

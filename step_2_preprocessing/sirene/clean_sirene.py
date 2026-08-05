"""
clean_sirene.py

Cleans SIRENE (SIRET) dataset

"""
from typing import Dict,List
import geopandas as gpd
import pandas as pd
from pathlib import Path
import yaml
with open("config/svi_config.yaml", "r") as file:
    config = yaml.safe_load(file)

INPUT_PATH:Path = Path(config["preprocessing"]["sirene"]["input_path"])
OUTPUT_PATH:Path = Path(config["preprocessing"]["sirene"]["output_path"])
COLUMNS_OF_INTEREST:List[str] = config["preprocessing"]["sirene"]["columns_of_interest"]
#CHUNK = config["preprocessing"]["sirene"]["chunk_size"]
CRS = config["projection"]["crs"]
WORKERS_MAP:Dict = dict(config["preprocessing"]["sirene"]["workers_map"])


def load_sirene() -> pd.DataFrame:
    """Loads SIRENE (SIRET) DataFrame"""
    path = INPUT_PATH
    if not path.exists():
        raise FileNotFoundError(f"SIRENE(SIRET) not found at {path}")
    df:pd.DataFrame = pd.read_csv(path, 
                                  usecols=COLUMNS_OF_INTEREST,
                                  dtype={"activitePrincipaleEtablissement":str,
                                         "siret" :str,
                                         "trancheEffectifsEtablissement":str,
                                         "coordonneeLambertAbscisseEtablissement":str,
                                         "coordonneeLambertOrdonneeEtablissement":str,
                                         "etatAdministratifEtablissement":str},
                                  low_memory=True)
    df = df[df["etatAdministratifEtablissement"] == "A"].reset_index(drop=True) # A = Active, F = Closed
    df["coordonneeLambertAbscisseEtablissement"] = pd.to_numeric(df["coordonneeLambertAbscisseEtablissement"], errors="coerce")
    df["coordonneeLambertOrdonneeEtablissement"] = pd.to_numeric(df["coordonneeLambertOrdonneeEtablissement"], errors="coerce")
    # Removing null coordinates
    df = df.dropna(subset=[
        "coordonneeLambertAbscisseEtablissement",
        "coordonneeLambertOrdonneeEtablissement"])
    return df
    
def clean_sirene(df : pd.DataFrame) -> gpd.GeoDataFrame :
    """Cleans SIRENE(SIRET)"""
    # Reprojection
    df["estimated_workers"] = (df["trancheEffectifsEtablissement"]
                               .map(WORKERS_MAP)
                               .fillna(0)
                               .astype(float))
    gdf = gpd.GeoDataFrame(df,
                            geometry=gpd.points_from_xy(
                                df["coordonneeLambertAbscisseEtablissement"],
                                df["coordonneeLambertOrdonneeEtablissement"]),
                            crs=CRS)
    gdf = gdf.drop(columns=["coordonneeLambertAbscisseEtablissement", 
                            "coordonneeLambertOrdonneeEtablissement",
                            "trancheEffectifsEtablissement",
                            "etatAdministratifEtablissement"]).reset_index(drop=True)
    return gdf

def export_sirene(gdf:gpd.GeoDataFrame) -> None:
    """Exports cleaned SIRENE"""
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_parquet(OUTPUT_PATH, compression="brotli")
    print(f"SIRENE export to {OUTPUT_PATH}")

if __name__=="__main__":
    gdf_sirene = load_sirene()
    cleaned = clean_sirene(gdf_sirene)
    export_sirene(cleaned)



    

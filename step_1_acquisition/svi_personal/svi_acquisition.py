"""
svi_acquisition.py

Script for Street View Images acquisition
"""
from typing import List, Tuple, Dict
import json
import random
import time
from dataclasses import dataclass, asdict, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import geopandas as gpd
import pandas as pd
import pyproj
import requests
import shapely
from shapely.geometry import Point, Polygon, LineString
from zoneinfo import ZoneInfo

################## Configuration file
import yaml
with open("config/svi_config.yaml", "r") as file:
    config = yaml.safe_load(file)
#json_config = json.dumps(config, indent=4)

################## Script 
# CRS
def api_right_crs(geodata : gpd.GeoDataFrame)->gpd.GeoDataFrame:
    """Reprojects the geodataframe to the right CRS"""
    print("Reprojection to API CRS done!")
    return geodata.to_crs(config['API']['crs'])

# IRIS
def load_iris() -> gpd.GeoDataFrame :
    """Loads grouped IRIS"""
    dataframe = gpd.read_file(config['INPUT_PATHS']['iris']['path'])
    dataframe["NE_ID"] = dataframe["NE_ID"].astype(str).copy()
    dataframe = dataframe.reset_index(drop=True)
    return dataframe

def load_dico()-> pd.DataFrame:
    """Loads the translation sheet from Orange to IRIS ids"""
    path : Path = Path(config['INPUT_PATHS']['orange_dico']['path'])
    list_to_str : list[str] = config['INPUT_PATHS']['orange_dico']['columns']

    if not path.exists():
        raise FileNotFoundError(f"File not found at {path}")
    
    print("Loading translation sheet ...")
    dataframe = pd.read_excel(path, 
                              sheet_name="Dico_Iris2021_Lev1_2_3_original",
                              usecols= config['INPUT_PATHS']['orange_dico']['columns'])
    dataframe[list_to_str]=dataframe[list_to_str].astype(str).copy()
    dataframe = dataframe.reset_index(drop=True)
    return dataframe

def iris_filter(dep_number:int, iris:gpd.GeoDataFrame, dico:pd.DataFrame) -> gpd.GeoDataFrame:
    """Selects only grouped iris included in the departments of the configuration file"""
    if dep_number < 10 :
        value = str(dep_number).zfill(2)
    else :
        value = str(dep_number)
    insee_of_interest = []
    for index in range(0, len(dico["INSEE_COM"])):
        if dico["INSEE_COM"][index][0:2]==value:
            insee_of_interest.append(dico.loc[index]["Lev3_NE_ID"])
    iris_filtered = iris[iris["NE_ID"].astype(str).isin(insee_of_interest)]
    print("IRIS correctly filtered!")
    return iris_filtered

# ROADS
def correct_path(number : int) -> Path:
    """Creates a correct path"""
    if number < 10 :
        value = str(number).zfill(2)
    else :
        value = str(number)
    return Path(config['INPUT_PATHS']['roads']['path']) / f"topo_D0{value}/BDTOPO_3-5_TOUSTHEMES_GPKG_LAMB93_D0{value}_2025-12-15/BDTOPO/1_DONNEES_LIVRAISON_2025-12-00078/BDT_3-5_GPKG_LAMB93_D0{value}_ED2025-12-15/BDT_3-5_GPKG_LAMB93_D0{value}-ED2025-12-15.gpkg"

def load_roads(path: Path) -> gpd.GeoDataFrame:
    """Reads file containing roads for one department"""
    if not path.exists():
        raise FileNotFoundError(f"There no path such as {path}")
    print("ROADS correctly loaded!")
    return gpd.read_file(path, layer=config['INPUT_PATHS']['roads']['layer'], columns=config['INPUT_PATHS']['roads']['columns'])

def roads_buffer(distance : float, geodata : gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Creates a buffer around roads"""
    if distance < 0 :
        raise ValueError(f"Buffer's distance should be >= 0")
    geodata["length"] = geodata.length
    geodata["geometry"] = geodata.geometry.buffer(distance=distance) 
    print("Buffer correctly applied!")
    return geodata 

# PANORAMAX
def create_output_path(wanted_path:str):
    """Create correct output path for metadata and images downloading"""
    return

def get_function(url: str, **kwargs) -> requests.Response:
    session = requests.Session()
    #session.headers["User-Agent"] = "PanoramaxDownloader/3.0 (research)"
    session.headers["User-Agent"] = "SVI_acquisition"
    last_exc: Exception = Exception("unknown")
    for attempt in range(config['API']['api_retry_max_attempts']):
        try:
            return session.get(url, timeout=config['API']['api_timeout_seconds'], **kwargs)
        except requests.exceptions.RequestException as exc:
            last_exc = exc
            if attempt < config['API']['api_retry_max_attempts']- 1:
                time.sleep(config['API']['api_retry_delay_seconds'])
    raise last_exc

def bbox_right_format(road:gpd.GeoDataFrame)-> str:
    """Returns the correct string for API requests"""
    road_bounds = tuple(road.total_bounds)
    if not road_bounds:
        print("Invalid geometry")
        return ""  
    west, south, east, north = (
        road_bounds[0],
        road_bounds[1],
        road_bounds[2],
        road_bounds[3])
    return f"{west},{south},{east},{north}"

def select_best_image(road_features : List[Dict])->Dict:
    """Select the most recent PANORAMAX image found for a road in a specific IRIS"""
    if len(road_features)==1:
        return road_features[0] 
    roll_camera:List[float] = []
    pitch_camera:List[float] = []
    best_image:Dict = {}
    date_last_update:datetime = datetime(2000,1,1, 23, 33, 10,tzinfo=ZoneInfo('Asia/Kolkata')) 
    for index in range(0,len(road_features)):
        date_from_dict:datetime = datetime.fromisoformat(road_features[index]["properties"]["updated"])
        if date_from_dict > date_last_update:
            best_image = road_features[index].copy()
            date_last_update = date_from_dict
        else :
            continue
    return best_image

def road_contains_svi(road:gpd.GeoDataFrame, limit:float) -> bool:
    """Returns True if the road contains a least 1 image, False in the other case"""
    url = f"{config['API']['api_base_url']}/search"
    params={
        "bbox" : bbox_right_format(road),
        "limit" : min(limit, 500)
    }
    try:
        resp = get_function(url=url, params=params)
        #print("Reponse status", resp.status_code, "\n\n")
        if resp.status_code != 200:
            return False
        data = resp.json()
        features:List[Dict] = data.get("features", [])
        #print("Features", features)
        if len(features)>=1:
            print("There are images for this road!!!\n")
            return True
        else :
            print("There are NO images for this road...\n")
            return False 
    except Exception as exc:
        print(f"[API ERR] {exc}")
        return False

def weight_roads(roads:gpd.GeoDataFrame)-> pd.Series:
    """Gives weights to roads"""
    print("Weights applied to each road in the IRIS unit")
    return roads["length"] / roads["length"].sum()

def roads_with_svi(grouped_iris : gpd.GeoDataFrame, 
                    roads_with_buffer : gpd.GeoDataFrame) -> List[gpd.GeoDataFrame]:
    """Returns the most interesting routes containing SVI in an IRIS"""
    ### Variables
    nb_images_per_iris:int = config['API']['nb_images_per_iris'] # The objective is to have x images per iris
    if nb_images_per_iris <=0 or nb_images_per_iris is None:
        raise ValueError("The number of images per IRIS should be > 0")
    blacklist_index_to_exclude:List[int] = []
    roads_with_svi:List[gpd.GeoDataFrame] =[]
    initial_length:int=len(roads_with_buffer)

    # Indexing
    roads_with_buffer["initial_index"] = roads_with_buffer.geometry.index
    roads_with_buffer = roads_with_buffer.reset_index(drop=True)

    ### Loop searching for images per iris
    for index in range(0, len(grouped_iris)):
        #roads_with_buffer = roads_with_buffer.drop(blacklist_index_to_exclude,axis=0, errors="ignore")
        roads_with_buffer = roads_with_buffer[~roads_with_buffer["initial_index"].isin(blacklist_index_to_exclude)].copy().reset_index(drop=True)
        if len(roads_with_buffer) == 0 : # No more roads to explore
            continue
        roads_per_iris = gpd.clip(
            gdf=roads_with_buffer,
            mask=grouped_iris.iloc[[index]],
            keep_geom_type=True
        )
        roads_per_iris["nb_iris"] = grouped_iris["NE_ID"].iloc[index]
        print("Clip ok!")
        #print("Roads in IRIS exist")
        images_still_to_find:int = nb_images_per_iris
        nb_roads_containing_images:int = 0
        while nb_roads_containing_images != nb_images_per_iris and nb_roads_containing_images <= nb_images_per_iris :
            if images_still_to_find == 0:
                break
            if len(blacklist_index_to_exclude)==initial_length: # All roads are used
                break
            #roads_per_iris = roads_per_iris.drop(blacklist_index_to_exclude, errors="ignore").copy()
            roads_per_iris = roads_per_iris[~roads_per_iris["initial_index"].isin(blacklist_index_to_exclude)].copy().reset_index(drop=True)
            if len(roads_per_iris) == 0:
                break
            # Gives a greater weight to long roads = more probable to have images
            weights:pd.Series|None= weight_roads(roads_per_iris)
            if (images_still_to_find*max(weights)/sum(weights))>1:
                weights = None
            if images_still_to_find >= len(roads_per_iris):
                break
            selected_roads : gpd.GeoDataFrame = roads_per_iris.sample(n=images_still_to_find, 
                                                                    weights=weights,
                                                                    replace=False,
                                                                    random_state=config['API']['random_seed'])
            #print("Random selection ok!")
            if len(selected_roads) == 0 :
                break # If iris doesn't contain any roads then ignore iris
            print("Searching images per selected road...")
            for id in range(0, len(selected_roads)):
                road_with_features:bool = road_contains_svi(road=selected_roads.iloc[[id]],limit=config['API']['api_search_factor'])
                if not road_with_features:
                    blacklist_index_to_exclude.append(selected_roads["initial_index"].iloc[id])
                    continue
                nb_roads_containing_images +=1
                images_still_to_find -=1
                roads_with_svi.append(selected_roads.iloc[[id]])
    print("Found all wanted roads in IRIS units") 
    return roads_with_svi

def write_metadata(roads_with_images:Dict, id_iris:str, nb_acquisition:int)->None:
    """Write json metadata"""
    output_dir:str = f"{config['API']['output_dir']}/{config['API']['dir_metadata']}"+f"/iris:{id_iris}_initial_index:{nb_acquisition}.json"
    output_path:Path = Path(output_dir)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_dir, "w") as file:
            json.dump(roads_with_images,file,indent=4)
    print(f"Json:{nb_acquisition}, correctly wrote for IRIS:{id_iris}\n\n")

def search_images(roads:List[gpd.GeoDataFrame], limit:float) -> List[Dict]:
    """Searchs images for a specific road"""
    final_features:List[Dict] = []
    for index in range(0,len(roads)):
        road : gpd.GeoDataFrame = roads[index].copy().reset_index(drop=True)
        url = f"{config['API']['api_base_url']}/search"
        params={
            "bbox" : bbox_right_format(road),
            "limit" : min(limit, 500)
        }
        try:
            resp = get_function(url=url, params=params)
            data = resp.json()
            features:List[Dict] = data.get("features", [])
            #print("Length features", len(features))
            #print("Features", features)
            feature_of_interest:Dict = select_best_image(features)
            #print("Feature of interest", feature_of_interest)
            # Adding initial_index and nb_iris to dict
            feature_of_interest["initial_index"] = str(road["initial_index"].iloc[0])
            feature_of_interest["id_iris"] = str(road["nb_iris"].iloc[0]) 
            final_features.append(feature_of_interest)
            #print("Final features", final_features)
            write_metadata(feature_of_interest,road["nb_iris"].iloc[0],road["initial_index"].iloc[0])
        except Exception as exc:
            print(f"[API ERR] {exc}")
            return []
    return final_features

def image_downloader(list_images:List[Dict])->None:
    """Downloads selected images"""
    # Variables
    session = requests.Session()
    base_img_dir:str = f"{config['API']['output_dir']}/{config['API']['dir_images']}"
    base_img_path:Path = Path(base_img_dir)
    base_img_path.mkdir(parents=True, exist_ok=True)
    base_url:str = f"{config['API']['api_base_url']}/pictures/"
    for index in range(0,len(list_images)):
        complete_url:str = base_url + f"{list_images[index]["id"]}/"+f"{config['API']['image_quality']}.jpg"
        img_path:str = base_img_dir + f"/iris:{list_images[index]["id_iris"]}_initial_index:{list_images[index]["initial_index"]}.jpg"
        try:
            respo = session.get(url=complete_url,
                                 timeout=config['API']['api_retry_max_attempts'], 
                                 stream=True)
            #print("Image download status:", respo.status_code)
            if respo.status_code != 200:
                print(f"[HTTP {respo.status_code}] {list_images[index]["id"]}…")
                continue
            with open(img_path, "wb") as f:
                for chunk in respo.iter_content(chunk_size=16_384):
                    f.write(chunk)
                    print(f"Image:{index} correctly downloaded!")
        except Exception as exc:
            print(f"{exc}")
            return

"""
#REVOIR nb_acquisition : il doit prendre en compte le nb d'images par iris
#EXCLUSION DES ROUTES DEJA DECTECTEES DANS roads_with_svi INCORRECT -> voir fonction pandas.drop
#PRENDRE EN COMPTE S'IL YA PAS ASSEZ D'IMAGES DANS UN IRIS, COMMENT GéRER?
Plan
#Sélectionner des routes aléatoirement et voir si elles contiennent des SVI
#Si oui, stocker ces routes dans une liste
#à partir d'une géométrie donner le bbox
#Ecrire les metadata pour ces routes en local
#Télécharger 8 images par IRIS

garder la meme session requests : écrire des cookies, accélérer le traitement
voir si je peux faire des boucles par nb_images_per_iris pour avoir id=1,2,3... au lieu de initial_index
"""



if __name__=="__main__":
    iris = load_iris()
    dico = load_dico()
    for n in config['DEPARTMENT']:
        iris_filtered = iris_filter(dep_number=n, iris=iris, dico=dico)
        iris_filtered = api_right_crs(iris_filtered).copy()
        #iris_filtered=iris_filtered.iloc[:3,]
        if n < 1 or n > 95 or not n : 
            raise ValueError("You should select a correct french department number between [1,95]")
        roads:gpd.GeoDataFrame = load_roads(path=correct_path(number=n))
        roads_with_buffer:gpd.GeoDataFrame = roads_buffer(distance=config['INPUT_PATHS']['roads']['buffer'],geodata=roads)
        roads_with_buffer = api_right_crs(roads_with_buffer).copy()
        available_roads_per_iris:List[gpd.GeoDataFrame] = roads_with_svi(iris_filtered,roads_with_buffer)
        available_images_per_iris:List[Dict] = search_images(roads=available_roads_per_iris,limit=config['API']['api_search_factor'])
        image_downloader(available_images_per_iris)
        
    
            
        

"""
svi_acquisition.py

Script for Street View Images acquisition
"""
from typing import List, Tuple, Dict
import json
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import geopandas as gpd
import pandas as pd
import requests
from shapely.geometry import Point

################## Configuration file
import yaml
# Read config file
with open("config/svi_config.yaml", "r") as file:
    config = yaml.safe_load(file)
#json_config = json.dumps(config, indent=4)

################## API
# Research session
SEARCH_SESSION:requests.Session = requests.Session()
SEARCH_SESSION.headers.update({"User-Agent": "SVI_acquisition"})

# Download session
DOWNLOAD_SESSION:requests.Session = requests.Session()
DOWNLOAD_SESSION.headers.update({"User-Agent": "SVI_acquisition"})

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

def load_urban_unity_of_interest()->gpd.GeoDataFrame:
    """Loads urban unity zones of interest, selected from a diffrent study"""
    path = Path(config['INPUT_PATHS']['uu']['path'])
    if not path.exists():
        raise FileNotFoundError(f"File not found at {path}")
    df = gpd.read_file(path, columns=config['INPUT_PATHS']['uu']['columns'])
    df = df[df["select"]==1].reset_index(drop=True)

    return df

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

def iris_filter(iris:gpd.GeoDataFrame, zone_of_interest:gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Selects only grouped iris included in the departments of the configuration file"""
    # Same CRS
    iris = iris.to_crs(config['CRS'])
    zone_of_interest = zone_of_interest.to_crs(config['CRS'])
    # Correcting geometries
    invalid_iris:pd.Series = ~iris.geometry.is_valid
    iris.loc[invalid_iris,"geometry"] =iris.loc[invalid_iris].buffer(0)
    invalid_uu:pd.Series = ~zone_of_interest.geometry.is_valid
    zone_of_interest.loc[invalid_uu,"geometry"] =zone_of_interest.loc[invalid_uu].buffer(0)
    # Clip to zones of interest
    iris_to_keep:gpd.GeoDataFrame = gpd.clip(iris, zone_of_interest, keep_geom_type=True) 
    iris_to_keep = iris_to_keep[iris_to_keep.geometry.type == "Polygon"]
    initial_ids:List[int] = iris_to_keep.index.tolist().copy()
    #iris_to_keep.to_file("test_clip_iris_uu.gpkg", driver="GPKG")
    print("IRIS filtered correctly!")
    return iris[iris.index.isin(initial_ids)].reset_index(drop=True)

def translate_orange_codes_to_insee(geodata:gpd.GeoDataFrame, dico:pd.DataFrame)->list[str]:
    """Returns a list of departments"""
    df_ids:pd.Series = geodata["NE_ID"]
    insee_of_interest:List[str] = []
    for id in range(len(df_ids)):
        sub_df:pd.Series = dico[dico["Lev3_NE_ID"]==df_ids.iloc[id]].reset_index(drop=True)
        for sub_id in range(len(sub_df)):
            insee_of_interest.append(sub_df["INSEE_COM"][sub_id][0:2])
    return list(set(insee_of_interest)) # Takes unique values
                
# ROADS
def correct_path(number : int) -> Path:
    """Creates a correct path"""
    if number < 10 :
        value = str(number).zfill(2)
        output_path:Path = Path(config['INPUT_PATHS']['roads']['path']) / f"topo_D0{value}/BDTOPO_3-5_TOUSTHEMES_GPKG_LAMB93_D0{value}_2025-12-15/BDTOPO/1_DONNEES_LIVRAISON_2025-12-00078/BDT_3-5_GPKG_LAMB93_D0{value}_ED2025-12-15/BDT_3-5_GPKG_LAMB93_D0{value}-ED2025-12-15.gpkg"
    elif number == 96:
        value = "R94"
        output_path:Path = Path(config['INPUT_PATHS']['roads']['path']) / f"topo_{value}/BDTOPO_3-5_TOUSTHEMES_GPKG_LAMB93_{value}_2025-12-15/BDTOPO/1_DONNEES_LIVRAISON_2025-12-00079/BDT_3-5_GPKG_LAMB93_{value}_ED2025-12-15/BDT_3-5_GPKG_LAMB93_{value}-ED2025-12-15.gpkg"
    else :
        value = str(number)
        output_path:Path = Path(config['INPUT_PATHS']['roads']['path']) / f"topo_D0{value}/BDTOPO_3-5_TOUSTHEMES_GPKG_LAMB93_D0{value}_2025-12-15/BDTOPO/1_DONNEES_LIVRAISON_2025-12-00078/BDT_3-5_GPKG_LAMB93_D0{value}_ED2025-12-15/BDT_3-5_GPKG_LAMB93_D0{value}-ED2025-12-15.gpkg"
    return output_path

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
    """One unique search function"""
    last_exc: Exception = Exception("unknown")
    for attempt in range(config['API']['api_retry_max_attempts']):
        try:
            response:requests.Response = SEARCH_SESSION.get(url,
                                                            timeout=config["API"]["api_timeout_seconds"],
                                                            **kwargs)
            return response
        except requests.exceptions.RequestException as exc:
            last_exc = exc
            if attempt < config['API']['api_retry_max_attempts'] - 1:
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
    best_image:List[Dict] = []
    last_year_acquisition:int = 0
    #date_last_update:datetime = datetime(2000,1,1, 23, 33, 10,tzinfo=ZoneInfo('Asia/Kolkata')) 
    for index in range(0,len(road_features)):
        date_from_dict:datetime = datetime.fromisoformat(road_features[index]["properties"]["updated"])
        if date_from_dict.year > last_year_acquisition:
            last_year_acquisition = date_from_dict.year
    for index in range(0,len(road_features)):
        date_from_dict:datetime = datetime.fromisoformat(road_features[index]["properties"]["updated"])
        if date_from_dict.year == last_year_acquisition:
            best_image.append(road_features[index])
        else :
            continue
    return random.sample(best_image, 1)[0] # Take the first element = recent image picked randomly

def image_intersecting_with_buffer(road:gpd.GeoDataFrame, features:List[Dict])->List[Dict]:
    """Returns list of images ids intersecting road buffer"""
    list_dict:List[Dict] = []
    for id in range(len(features)):
        image_point:Point = Point(features[id]["geometry"]["coordinates"][0],
                                  features[id]["geometry"]["coordinates"][1])
        intersection:bool = road.contains(other=image_point, align=True).iloc[0]
        #print("Intersection ok?", intersection)
        if intersection:
            list_dict.append(features[id])
        else:
            continue
    return list_dict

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
        if len(image_intersecting_with_buffer(road, features))>=1:
            print("There are images for this road!!!\n")
            return True
        else :
            print("NO images for this road...\n")
            return False 
    except Exception as exc:
        print(f"[API ERR] {exc}")
        return False

def weight_roads(roads:gpd.GeoDataFrame)-> pd.Series:
    """Gives weights to roads"""
    #print("Weights applied to each road in the IRIS unit")
    return roads["length"] / roads["length"].sum()

def roads_with_svi(grouped_iris : gpd.GeoDataFrame, 
                    roads_with_buffer : gpd.GeoDataFrame) -> List[gpd.GeoDataFrame]:
    """Returns the most interesting roads containing SVI in an IRIS"""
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
        # Skip zones with already existing images
        if Path(config["API"]["output_dir"] + f"/iris_{grouped_iris['NE_ID'].iloc[index]}").exists():
            continue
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
                blacklist_index_to_exclude.append(selected_roads["initial_index"].iloc[id])
    print("Found all wanted roads in IRIS units") 
    return roads_with_svi

def write_mdata(roads_features:List[List[Dict]])->None:
    """Write json metadata"""
    for id_lev_0 in range(0,len(roads_features)):
        for id_lev_1 in range(0,len(roads_features[id_lev_0])):
            id_iris = roads_features[id_lev_0][id_lev_1]["id_iris"]
            output_dir:str = f"{config['API']['output_dir']}/{config['API']['dir_metadata']}"+f"/iris_{id_iris}/" + f"{id_lev_1}.json"
            output_path:Path = Path(output_dir)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_dir, "w") as file:
                json.dump(roads_features[id_lev_0][id_lev_1],file,indent=4)
            print(f"Json:{id_lev_1}, correctly wrote for IRIS:{id_iris}\n\n")

def iris_enough_images(features_per_iris: List[List[Dict]])-> List[List[Dict]]:
    """Exclude iris not having enough images"""
    list_exclude:List[List[Dict]] = []
    nb_images_to_have:int = config['API']['nb_images_per_iris']
    for id in range(len(features_per_iris)):
        if not len(features_per_iris[id]) == nb_images_to_have:
            list_exclude.append(features_per_iris[id])
        else:
            continue
    print("IRIS without enough images are excluded")
    return list(filter(lambda x: x not in list_exclude, features_per_iris))

def search_images(roads:List[gpd.GeoDataFrame], limit:float) -> List[List[Dict]]:
    """Searchs images for a specific road"""
    final_features:List[List[Dict]] = []
    iris_id:str = ""
    same_list:bool = False
    for index in range(0,len(roads)):
        road : gpd.GeoDataFrame = roads[index].copy().reset_index(drop=True)
        print("Initial IRIS",iris_id)
        print("Actual IRIS", str(road["nb_iris"].iloc[0]))
        if index == 0:
            iris_id = str(road["nb_iris"].iloc[0])
        elif iris_id == str(road["nb_iris"].iloc[0]):
            same_list = True
            print("Same IRIS")
        else:
            same_list = False
            iris_id = str(road["nb_iris"].iloc[0])
            print("Not same IRIS")
        url = f"{config['API']['api_base_url']}/search"
        params={
            "bbox" : bbox_right_format(road),
            "limit" : min(limit, 500)
        }
        try:
            resp = get_function(url=url, params=params)
            data = resp.json()
            features:List[Dict] = data.get("features", [])
            features_intersecting_buffer:List[Dict] = image_intersecting_with_buffer(road, features)
            #print("Length features", len(features))
            #print("Features", features)
            feature_of_interest:Dict = select_best_image(features_intersecting_buffer)
            #print("Feature of interest", feature_of_interest)
            # Adding initial_index and nb_iris to dict
            feature_of_interest["initial_index"] = str(road["initial_index"].iloc[0])
            feature_of_interest["id_iris"] = str(road["nb_iris"].iloc[0]) 
            if len(final_features)==0:
                final_features.append([feature_of_interest])
                print("1st feature correctly added to a new list !\n\n")
                continue
            elif same_list:
                final_features[len(final_features)-1].append(feature_of_interest)
                print("Feature correctly added to previous list !\n\n")
                continue
            else:
                final_features.append([feature_of_interest])
                print("New feature correctly added to list !\n\n")
                continue
        except requests.exceptions.RequestException as exc:
            print(f"[NETWORK ERROR] {exc}")
            continue
        except Exception as exc:
            print(f"[PROCESSING ERROR] {exc}")
            continue
    final_features = iris_enough_images(final_features).copy()
    #write_mdata(final_features)
    return final_features

def image_downloader(list_images:List[List[Dict]])->None:
    """Downloads selected images"""
    # Variables
    base_img_dir:str = f"{config['API']['output_dir']}"
    base_img_path:Path = Path(base_img_dir)
    base_img_path.mkdir(parents=True, exist_ok=True)
    base_url:str = f"{config['API']['api_base_url']}/pictures/"
    for id_lev_0 in range(0,len(list_images)):
        for id_lev_1 in range(0,len(list_images[id_lev_0])):
            complete_url:str = base_url + f"{list_images[id_lev_0][id_lev_1]['id']}/" + f"{config['API']['image_quality']}.jpg"
            img_path:str = base_img_dir + f"/iris_{list_images[id_lev_0][id_lev_1]['id_iris']}/" + f"{id_lev_1}.jpg"
            Path(img_path).parent.mkdir(parents=True, exist_ok=True)
            success:bool = False
            for attempt in range(config["API"]["api_retry_max_attempts"]):
                try:
                    respo = DOWNLOAD_SESSION.get(url=complete_url,
                                        timeout=config['API']['api_timeout_seconds'], 
                                        stream=True)
                    #print("Image download status:", respo.status_code)
                    if respo.status_code != 200:
                         print(f"[HTTP {respo.status_code}]")
                         continue
                    success = True
                    with open(img_path, "wb") as f:
                        for chunk in respo.iter_content(chunk_size=16_384):
                            f.write(chunk)
                            print(f"Image:{id_lev_1} correctly downloaded!")
                    time.sleep(config["API"]["api_delay_between_dl"])
                    break
                except requests.exceptions.RequestException as exc:
                    print(f"Retry {attempt+1} : {exc}")
                    time.sleep(config["API"]["api_retry_delay_seconds"])
                    continue
            if not success:
                print(f"Failed download : {complete_url}")
                continue
        continue


if __name__=="__main__":
    iris:gpd.GeoDataFrame = load_iris()
    dico:pd.DataFrame = load_dico()
    zone_interest:gpd.GeoDataFrame = load_urban_unity_of_interest()
    iris_filtered:gpd.GeoDataFrame = iris_filter(iris, zone_interest)
    iris_filtered = api_right_crs(iris_filtered).copy()
    #iris_filtered=iris_filtered.iloc[:3,]
    dep_of_interest:List[str] = translate_orange_codes_to_insee(iris_filtered,dico)
    # write new dep in yaml
    for n in config['DEPARTMENT']:
        if int(n) < 1 or int(n) > 96 : 
            raise ValueError("You should select a correct french department number between [1,96]")
        roads:gpd.GeoDataFrame = load_roads(path=correct_path(number=n))
        roads_with_buffer:gpd.GeoDataFrame = roads_buffer(distance=config['INPUT_PATHS']['roads']['buffer'],geodata=roads)
        roads_with_buffer = api_right_crs(roads_with_buffer).copy()
        available_roads_per_iris:List[gpd.GeoDataFrame] = roads_with_svi(iris_filtered,roads_with_buffer)
        available_images_per_iris:List[List[Dict]] = search_images(roads=available_roads_per_iris,limit=config['API']['api_search_factor'])
        image_downloader(available_images_per_iris)
        
    
            
        

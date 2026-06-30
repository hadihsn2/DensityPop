"""
svi_clean.py

Script processes downloaded Street View Images
"""
from typing import List, Tuple
from pathlib import Path
from typing import List, Tuple

import os
import numpy as np
import cv2

################## Configuration file
import yaml
with open("config/svi_config.yaml", "r") as file:
    config = yaml.safe_load(file)

def list_img_names()->List[str]:
    """Returns a list of files/images names in a directory"""
    path:Path = Path(config['SVI']['input_path'])
    print(f"Length list: {len(os.listdir(path))}")
    return os.listdir(path).copy()

def images_bbox(dimensions: Tuple)->Tuple:
    """Returns a bbox around the center point of an image.
    Dimensions : tuple(height, width)"""
    height, width = dimensions
    center_point:Tuple = (width/2, height/2)
    wanted_size:float = config['SVI']['wanted_size']
    bbox:Tuple = (int(center_point[1]-(wanted_size/2)),
                  int(center_point[1]+(wanted_size/2)),
                  int(center_point[0]-(wanted_size/2)), 
                  int(center_point[0]+(wanted_size/2)),
                  ) #(Ymin,Ymax,Xmin,Xmax)
    return bbox

def crop_images(names_images:List[str]) -> None:
    """Crops images to desired size"""
    base_input_dir:Path = Path(config['SVI']['input_path'])
    base_output_dir:Path = Path(config['SVI']['resized_path'])
    Path(base_output_dir).mkdir(parents=True, exist_ok=True)
    for index in range(0,len(names_images)):
        print(f"Image name:{list_img_names()[index]}")
        dir_local_image:Path = base_input_dir / Path(f"{names_images[index]}")
        image:np.ndarray|None = cv2.imread(dir_local_image)
        #cv2.imshow("Initial image",image)
        if image is None:
            raise ValueError(f"Unable to load image: {base_input_dir / Path(f"{names_images[index]}")}")
        image_dimensions:Tuple = image.shape[:2]
        image_bbox:Tuple = images_bbox(dimensions=image_dimensions)
        image_resized:np.ndarray = image[image_bbox[0]:image_bbox[1],
                                        image_bbox[2]:image_bbox[3]].copy()
        output_dir:Path = base_output_dir / Path(f"{names_images[index]}")
        #print(f"Output path:{base_output_dir / Path(f"{names_images[index]}")}")
        print(f"List of images: {names_images}")
        cv2.imwrite(str(output_dir), image_resized) 

if __name__=="__main__":
    list_names:List[str] = list_img_names()
    crop_images(list_names)
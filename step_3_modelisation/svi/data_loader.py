import os
import glob
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
import geopandas as gpd
from PIL import Image

################## Configuration file
import yaml
with open("config/svi_config.yaml", "r") as file:
    config = yaml.safe_load(file)


class DLDataLoader:
    def __init__(self,
                 vectorial_dir:str,
                 pano_dir:str,
                 reference_dir:str,
                 mode:str=config['SVI']['mode']) -> None:
        """
        Args
        vectorial_dir: indicators data such as OSM...
        pano_dir: panoramax images
        reference_dir: orange dataset
        mode: train or test"""
        print(f"Initializing MultiModalDataset in {mode} mode...")
        pass
"""
data_loader.py
Loads data into an understandable format for deep learning
"""
from sklearn.preprocessing import StandardScaler
import os
import joblib
from pathlib import Path
from typing import Dict, List
import pandas as pd
import numpy as np
from PIL import Image
import torch
from torch import Tensor
from torch.utils.data import Dataset
from torchvision import transforms

class DLDataLoader(Dataset):
    """Class returns tensors for data"""
    
    def __init__(self,
                 csv_df:pd.DataFrame,
                 pano_dir:str,
                 config:Dict,
                 mode: str)-> None:
        super().__init__()
        """
        csv_dir: data integrating indicators created 
        pano_dir: panoramax images
        config
        """
        #print(f"Initializing DLDataLoader in {mode} mode...")
        #self.mode = mode
        self.config = config
        self.df:pd.DataFrame = csv_df
        self.pano_dir:Path = Path(pano_dir)

        self.dim_image:int = self.config["DL"]["size_image"]
        self.mode = mode
        self.iris_ids:pd.Series = self.df["zone_id"]
        
        # Features normalisation
        USE_TABULAR: bool = self.config["DL"].get("use_tabular", True)
        if USE_TABULAR:
            self.features:np.ndarray = self.df.drop(columns=["zone_id", "pop_density", "dep", "UU2020"]).values.astype(np.float32)
            metrics_path:Path = Path(f"{self.config['DL']['metrics']}")
            metrics_path.mkdir(parents=True,exist_ok=True)
            scaler_path: Path = metrics_path / "tabular_scaler.pkl"
            if self.mode == "train":
                features_scaler: StandardScaler = StandardScaler().fit(self.features)
                self.features = features_scaler.transform(self.features)
                joblib.dump(features_scaler, scaler_path)
            else: 
                features_scaler: StandardScaler = joblib.load(scaler_path)
                self.features = features_scaler.transform(self.features)
        else:
            self.features = np.empty(
                (len(self.df), 0),
                dtype=np.float32)
        """
        print(self.df.columns)
        print(self.features.shape)
        print(self.df.dtypes)
        """
        # Target normalisation (sans normalisation pour le moment)
        """
        print("\n",self.df["pop_density"].describe(),"\n")
        """
        self.targets:np.ndarray = np.log1p(self.df["pop_density"].values)
        #self.targets:np.ndarray = self.df["pop_density"].values.astype(np.float32) # without normalisation
        """
        print("Target min :", self.targets.min())
        print("Target max :", self.targets.max())
        print("Target mean:", self.targets.mean())
        print("Target std :", self.targets.std())
        """
        IMAGENET_MEAN = self.config["DL"]["imagenet"]["mean"]
        IMAGENET_STD = self.config["DL"]["imagenet"]["std"]
        
        if self.mode == "train":
            self.image_transform = transforms.Compose([
                transforms.Resize((self.dim_image, self.dim_image)),
                transforms.RandomHorizontalFlip(p=0.5), # keep small rotation because 180 rotation for the model is none sense
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ])
        else:  # val / test : no augmentation, only resize + normalize
            self.image_transform = transforms.Compose([
                transforms.Resize((self.dim_image, self.dim_image)),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ])
        
    def __len__(self)->int:
        """Length of the static dataset"""
        return len(self.df)
    
    def image_exists_in_area(self, iris_id:str)->bool: 
        """Returns True or False if images exits for specific area""" 
        iris_folder:Path = Path(self.pano_dir / f"iris_{iris_id}")
        exists:bool = iris_folder.exists()
        return exists
    
    def load_images(self, iris_id:str)->Tensor:
        """Loads images from a specific folder into tensors"""
        iris_folder:Path = Path(self.pano_dir / f"iris_{iris_id}")
        image_tensors:List[Tensor] = []
        image_paths:List[Path] = sorted(iris_folder.glob("*.jpg"))
        for image_path in image_paths:
            image:Image.Image = Image.open(image_path).convert("RGB")
            image_tensor:Tensor = Tensor(self.image_transform(image))
            image_tensors.append(image_tensor)
        images_tensor:Tensor = torch.stack(image_tensors)
        return images_tensor
    
    def __getitem__(self, idx:int) -> Dict[str,Tensor]:
        """Accessing to an element"""
        iris_id:str = str(self.iris_ids.iloc[idx])
        
        if self.config["DL"]["use_images"]:
            if self.image_exists_in_area(iris_id):
                images = self.load_images(iris_id)
            else:
                images = torch.zeros(
                (self.config["API"]["nb_images_per_iris"],
                    3,
                    self.dim_image,
                    self.dim_image))
        else:
            images = torch.empty(0)
        features:Tensor = torch.tensor(self.features[idx],
                                       dtype=torch.float32)
        target:Tensor = torch.tensor(self.targets[idx],
                                     dtype=torch.float32)
        return {
            "images": images,
            "features": features,
            "target": target}
    
    

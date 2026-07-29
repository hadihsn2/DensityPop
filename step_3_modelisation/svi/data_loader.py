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
                 config:Dict)-> None:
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
        """
        self.df:pd.DataFrame = pd.read_csv(csv_path)

        # Splitting data
        X:np.ndarray = self.df.drop(columns=["id_iris", "density", "mode"]).values.astype(np.float32)
        Y:np.ndarray = self.df["density"].to_xarray()
        X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=config["DL"]["test_size"], random_state=config["DL"]["random_state"])
        """
        
        """
        X_train:np.ndarray = self.df[self.df["mode"]=="train"].drop(columns=["id_iris", "density", "mode"]).values.astype(np.float32)
        Y_train:np.ndarray = self.df["density" and self.df["mode"]=="train"].values.astype(np.float32)
        X_test:np.ndarray = self.df[self.df["mode"]=="test"].drop(columns=["id_iris", "density", "mode"]).values.astype(np.float32)
        Y_test:np.ndarray = self.df["density" and self.df["mode"]=="test"].values.astype(np.float32)
        """
        """
        if self.mode == "train":
            X_train = scaler.fit_transform(X_train)
            Y_train = scaler.fit_transform(Y_train)
            joblib.dump(scaler, f"{config["DL"]["stats"]}/tabular_scaler.pkl")
            joblib.dump(scaler, f"{config["DL"]["stats"]}/target_scaler.pkl")
        elif self.mode == "test":
            X_test = scaler.transform(X_test)
            Y_test = scaler.transform(Y_test)
        else :
            raise ValueError(f"{self.mode} is not correct, enter 'train' or 'test'")
        
        """
        """
        if self.mode == "train":
            self.df = self.df[self.df["mode"]=="train"]
        elif self.mode == "test":
            self.df = self.df[self.df["mode"]=="test"]
        else:
            raise ValueError(f"{self.mode} is not correct, enter 'train' or 'test'")
        """
        self.iris_ids:pd.Series = self.df["id_iris"]
        
        # Features normalisation
        self.features:np.ndarray = self.df.drop(columns=["id_iris", "density", "mode"]).values.astype(np.float32)
        metrics_path:Path = Path(f"{self.config["DL"]["metrics"]}")
        metrics_path.mkdir(parents=True,exist_ok=True)
        if self.config["DL"]["mode"] == "train":
            features_scaler = StandardScaler().fit(self.features)
            self.features = features_scaler.transform(self.features)
            joblib.dump(features_scaler, metrics_path / f"tabular_scaler.pkl")
        elif self.config["DL"]["mode"]  == "test":
            features_scaler = joblib.load(metrics_path / f"tabular_scaler.pkl")
            self.features = features_scaler.transform(self.features)
        else:
            raise ValueError(f"{self.config["DL"]["mode"]} is not correct, enter 'train' or 'test'")
        
        # Target normalisation
        self.targets:np.ndarray = np.log1p(self.df["density"].values)
        
        """
        if self.mode == "train":
            self.targets:np.ndarray = Y_train
            self.features:np.ndarray = X_train
        elif self.mode == "test":
            self.targets:np.ndarray = Y_test
            self.features:np.ndarray = X_test
        else : 
            raise ValueError(f"{self.mode} is not correct, enter 'train' or 'test'")
        """
        self.image_transform = transforms.Compose([
            transforms.Resize((self.dim_image,self.dim_image)),
            transforms.ToTensor()])
        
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
        
        if self.image_exists_in_area(iris_id):
            images:Tensor = self.load_images(iris_id)
        else:
            images:Tensor = torch.zeros((self.config["API"]["nb_images_per_iris"], 3, self.dim_image, self.dim_image)) # (nb_images_per_zone, RGB, Height, Width)
        features:Tensor = torch.tensor(self.features[idx],
                                       dtype=torch.float32)
        target:Tensor = torch.tensor(self.targets[idx],
                                     dtype=torch.float32)
        return {
            "images": images,
            "features": features,
            "target": target}
    
    

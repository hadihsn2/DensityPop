"""
deep_learning.py

Main pipeline for DL analysis
"""
import os
from typing import Dict, List
from abc import ABC, abstractmethod
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import torch
import torch.nn as nn
from torch import Tensor
from torchvision.models import vit_b_16, ViT_B_16_Weights
from torch.utils.data import DataLoader
#from vit_pytorch import ViT
from step_3_modelisation.svi.data_loader import DLDataLoader
from torch.utils.tensorboard import SummaryWriter

import yaml
with open("config/svi_config.yaml", "r") as file:
    config = yaml.safe_load(file) 

# Variables from config file
PANO_PATH:Path = config["DL"]["dl_path"]
CSV_PATH:Path = config["DL"]["csv_path"]
MODE:str = config["DL"]["mode"]
RANDOM_STATE = config["DL"]["random_state"]
TEST_SIZE = config["DL"]["test_size"]
WEIGHTS = ViT_B_16_Weights.IMAGENET1K_V1
BATCH_SIZE = config["DL"]["batch_size"]
RESULTS_DIR = config["DL"]["experiments"]
N_EPOCHS = config["DL"]["n_epochs"]
USE_IMAGES:bool = config["DL"]["use_images"]
LIST_DIR:List[str] = [config["DL"]["models"],
                      config["DL"]["experiments"]]
BASE_MODEL_NAME:str = config["DL"]["backbone"]["name"]
POOLING:str = config["DL"]["backbone"]["pooling"]
FREEZE_BACKBONE:bool = config["DL"]["backbone"]["freeze"]
SIZE_IMAGE:int = config["DL"]["size_image"]
DEVICE:torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_ID = f"{BASE_MODEL_NAME}"
if USE_IMAGES:
    MODEL_ID += "_svi"
else:
    MODEL_ID += "_tabular"
MODEL_ID += f"_{POOLING}"

def exp_number()->int:
    """Returns the number of experience"""
    path:Path = Path(config["DL"]["experiments"])
    if not path.exists():
        return 1
    list_files:List[str]|None = os.listdir(path)
    if not list_files:
        return 1
    for file_name in list_files:
        digits = [int(x) for x in file_name.split("_") if x.isdigit()]
        if len(digits)==0:
            return 1
    return max(digits)
    
def create_wanted_directories(list_dir:List[str])->None:
    """Creates wanted directories for results"""
    for dir in list_dir:
        Path(dir).mkdir(parents=True,exist_ok=True)
        continue

def only_zones_with_svi()->List[str]:
    """Returns a list of zones having SVI"""
    all_files_names:List[str]|None = os.listdir(PANO_PATH)
    zones_of_interest:List[str] = []
    for index in range(len(all_files_names)):
        if "iris" in all_files_names[index]:
            zone_code:List[str] = [str(x) for x in all_files_names[index].split("_") if x.isdigit()]
            zones_of_interest.append(zone_code[0])
    return zones_of_interest
        
def load_split_data()-> tuple[pd.DataFrame,pd.DataFrame]:
    """Loads either the train data or the test data"""
    df:pd.DataFrame = pd.read_csv(CSV_PATH)
    df["id_iris"] = df["id_iris"].astype(str)
    df = df[df["id_iris"].isin(only_zones_with_svi())].reset_index(drop=True)
    """
    X:np.ndarray = df.drop(columns=["id_iris", "density", "mode"]).values.astype(np.float32)
    Y:np.ndarray = df["density"].values.astype(np.float32).reshape((-1,1))
    """
    train_df, test_df = train_test_split(df, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)

class Backbone(nn.Module, ABC):
    """Abstract class for all image backbones"""
    def __init__(self)->None:
        super().__init__()
        self.embedding_dim:int
    @abstractmethod
    def forward(self,images:Tensor) -> Tensor:
        """Returns one embedding for one image."""
        pass

class ViTBackbone(Backbone):
    def __init__(self):
        super().__init__()
        self.embedding_dim = 768
        self.model = vit_b_16(weights=WEIGHTS)

    def forward(self, images:Tensor)->Tensor:
        x = self.model._process_input(images)
        batch_size:int = x.shape[0]
        batch_class_token = self.model.class_token.expand(batch_size, -1, -1)
        x = torch.cat([batch_class_token, x], dim=1)
        x = self.model.encoder(x)
        return x[:,0]

class DinoBackbone(Backbone):
    def __init__(self):
        super().__init__()
        self.embedding_dim = 1536
        self.model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitg14')
    def forward(self, images:Tensor)->Tensor:
        embeddings:Tensor = self.model(images)
        return embeddings

BACKBONES:Dict[str, type[Backbone]] = {"vit_b16": ViTBackbone,
                                       "dinov2": DinoBackbone} # add backbones types if needed

def load_model(model_name:str)->Backbone:
    """Loads the chosen model in the config file"""
    if model_name not in BACKBONES:
        raise ValueError(f"Unknown backbone: {model_name}")
    backbone: Backbone = BACKBONES[model_name]()
    return backbone
    
class ImagePooling(nn.Module):
    """Transforms 8 image embeddings into 1 embedding"""
    def __init__(self, embedding_dim:int, method:str) -> None:
        super().__init__()
        self.embed_dim:int = embedding_dim
        self.method = method
        self.attention:nn.Linear = nn.Linear(self.embed_dim, 1)

    def forward(self, image_embeddings:Tensor)->Tensor:
        if self.method == "mean":
            return torch.mean(input=image_embeddings, dim=1)
        scores:Tensor = self.attention(image_embeddings)
        weights:Tensor = torch.softmax(scores,dim=1)
        return torch.sum(weights*image_embeddings,dim=1)

class PopulationDensityModel(nn.Module):
    """Class manages different data to population density prediction"""
    def __init__(self, backbone:Backbone, n_features:int, use_images:bool=False)->None:
        
        super().__init__()

        self.use_images:bool = use_images
        
        self.tabular_mlp:nn.Sequential = nn.Sequential(
            nn.Linear(n_features,64),
            nn.ReLU(),
            nn.Linear(64,128),
            nn.ReLU())
        
        self.backbone:Backbone = backbone
        if FREEZE_BACKBONE:
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False
        self.image_embedding_dim:int = self.backbone.embedding_dim
        self.image_pooling:ImagePooling = ImagePooling(method=POOLING,embedding_dim=self.image_embedding_dim)

        input_dim:int = 128
        if self.use_images:
            input_dim += self.image_embedding_dim 
            self.final_mlp:nn.Sequential = nn.Sequential(
                        nn.Linear(input_dim, 256),
                        nn.ReLU(),
                        nn.Linear(256, 64),
                        nn.ReLU(),
                        nn.Linear(64,1)) 
        else:
            self.final_mlp:nn.Sequential = nn.Sequential(
                                    nn.Linear(input_dim, 256),
                                    nn.ReLU(),
                                    nn.Linear(256, 64),
                                    nn.ReLU(),
                                    nn.Linear(64,1))                
        
    def forward(self, images:Tensor, features:Tensor)->Tensor:
        tabular_embedding:Tensor = self.tabular_mlp(features)
        if self.use_images:
            batch_size:int = images.shape[0] 
            images = images.view(batch_size*8, 3, SIZE_IMAGE, SIZE_IMAGE)
            image_embeddings:Tensor = self.backbone(images)
            image_embeddings = image_embeddings.view(batch_size, 8 ,self.image_embedding_dim)
            pooled_image_embedding:Tensor = self.image_pooling(image_embeddings)
            fusion_embedding:Tensor = (torch.cat([pooled_image_embedding,
                                                tabular_embedding], dim=1))
        else : 
            fusion_embedding = tabular_embedding
        prediction:Tensor = self.final_mlp(fusion_embedding)
        return prediction

def batch_to_device(batch: Dict[str, Tensor],
                    device: torch.device) -> Dict[str, Tensor]:
    return {key: value.to(device) for key, value in batch.items()}
    
def train_one_epoch(model:PopulationDensityModel,
                    dataloader:DataLoader,
                    optimizer:torch.optim.Optimizer,
                    criterion:nn.Module) -> float:
    """Trains model for 1 epoch only on the train set"""
    model.train().to(DEVICE)
    running_loss:float = 0.0
    for batch in dataloader:
        batch = batch_to_device(batch,DEVICE)
        images:Tensor = batch["images"]
        features:Tensor = batch["features"]
        targets:Tensor = batch["target"]
        predictions:Tensor = model(images,features)
        loss:Tensor = criterion(predictions.squeeze(), targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    epoch_loss:float = running_loss / len(dataloader)
    return epoch_loss

def validate_one_epoch(model:PopulationDensityModel,
                       dataloader:DataLoader,
                       criterion:nn.Module) -> tuple[float,float,float]:
    """Validates model for 1 epoch only on the validation set"""
    model.eval().to(DEVICE)
    validation_loss:float = 0.0
    all_predictions:List[float] = []
    all_targets:List[float] = []
    with torch.no_grad():
        for batch in dataloader:
            batch = batch_to_device(batch,DEVICE)
            images:Tensor = batch["images"]
            features:Tensor = batch["features"]
            targets:Tensor = batch["target"]
            predictions:Tensor = model(images,features)
            loss:Tensor = criterion(predictions.squeeze(), targets)
            validation_loss += loss.item()
            all_predictions.extend(predictions.squeeze().detach().cpu().numpy().tolist())
            all_targets.extend(targets.detach().cpu().numpy().tolist())
    validation_loss = validation_loss / len(dataloader)
    r2:float = r2_score(all_targets, all_predictions)
    mae:float = mean_absolute_error(all_targets, all_predictions)
    return validation_loss, mae, r2

def train_model(model:PopulationDensityModel,
                train_loader:DataLoader,
                test_loader:DataLoader,
                optimizer:torch.optim.Optimizer,
                criterion:nn.Module,
                n_epochs:int,
                n_exp:int) -> None:
    existing_model_dir:Path = Path(config["DL"]["models"]) / MODEL_ID
    existing_model_dir.mkdir(parents=True, exist_ok=True)
    info_path:Path = existing_model_dir / "info.yaml"
    if info_path.exists():
        with open(info_path, "r") as file:
            best_info:Dict = yaml.safe_load(file)
        best_val_loss:float = best_info["val_loss"]
    else:
        best_val_loss = np.inf
    metrics_row:Dict = {} #{"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "mae": mae, "r2": r2}
    list_metrics:List[Dict] = []
    # Directory path for all sort of results
    results_dir:Path =  Path(RESULTS_DIR) / Path(MODEL_ID) / f"exp_{n_exp}"
    writer:SummaryWriter = SummaryWriter(results_dir) # Tensor Board
    for epoch in range(n_epochs):
        train_loss:float = train_one_epoch(model,
                                           train_loader,
                                           optimizer,
                                           criterion)
        val_loss, mae, r2 = validate_one_epoch(model,
                                                test_loader,
                                                criterion)
        print(f"Epoch {epoch+1}/{n_epochs}")
        print(f"Train={train_loss:.4f}")
        print(f"Val={val_loss:.4f}")
        print(f"MAE={mae:.4f}")
        print(f"R2={r2:.4f}")
        metrics_row:Dict = {"epoch": int(epoch), 
                            "train_loss": float(train_loss), 
                            "val_loss": float(val_loss), 
                            "mae": float(mae), 
                            "r2": float(r2)}
        list_metrics.append(metrics_row)

        if val_loss < best_val_loss:   
            best_val_loss = val_loss
            torch.save(model.state_dict(),existing_model_dir / "best.pt")
            model_dir:Path = results_dir / f"best_epoch.pt"
            torch.save(model.state_dict(),model_dir)
            best_info:Dict = {"val_loss": float(val_loss),
                            "epoch": int(epoch),
                            "mae": float(mae),
                            "r2": float(r2),
                            "nb_experiment": int(n_exp)}
            with open(info_path,"w") as file:
                yaml.dump(best_info,file)

        # Add metrics into Tensor Board
        writer.add_scalar("Loss/train",train_loss,epoch)
        writer.add_scalar("Loss/val",val_loss,epoch)
        writer.add_scalar("mae", mae, epoch)
        writer.add_scalar("R2",r2,epoch)
    writer.close()
    metrics_df:pd.DataFrame = pd.DataFrame(list_metrics)
    # Saving results in the created directory
    metrics_dir:Path = results_dir / f"metrics.csv"
    metrics_df.to_csv(metrics_dir, index=False)
    config_dir:Path = results_dir / f"config.yaml"
    with open(config_dir,"w") as file:
        yaml.dump(config,file)
    
if __name__=="__main__":
    create_wanted_directories(LIST_DIR)
    train_tabular_data,test_tabular_data = load_split_data()
    train_dataset:DLDataLoader = DLDataLoader(train_tabular_data,str(PANO_PATH),config)

    # print(len(train_dataset)) # 14282

    # Sample for verification
    sample:Dict[str,Tensor] = train_dataset[0]
    #print(sample["images"].shape)
    #print(sample["features"].shape)
    #print(sample["target"].shape)

    test_dataset:DLDataLoader = DLDataLoader(test_tabular_data,str(PANO_PATH),config) 
    train_loader:DataLoader = DataLoader(dataset=train_dataset, 
                                         batch_size=BATCH_SIZE,
                                         shuffle=True,
                                         num_workers=0,
                                         pin_memory=True)
    
    batch:Dict[str, Tensor] = next(iter(train_loader))

    # Sample for verification
    #print(batch["images"].dtype)
    #print(batch["images"].shape)
    #print(batch["features"].shape)
    #print(batch["target"].dtype)
    #print(batch["target"].shape)

    test_loader:DataLoader = DataLoader(dataset=test_dataset, 
                                         batch_size=BATCH_SIZE,
                                         shuffle=False,
                                         num_workers=0,
                                         pin_memory=True)

    # Verification if pytorch uses GPU
    #print(DEVICE) # returns cuda
    #print(torch.cuda.is_available()) # True
    #print(torch.cuda.device_count()) # 1

    backbone:Backbone = load_model(BASE_MODEL_NAME)
    model:PopulationDensityModel = PopulationDensityModel(backbone=backbone, n_features=train_dataset.features.shape[1],use_images=USE_IMAGES)
    model = model.to(DEVICE)

    # Is there an existing model?
    model_path:Path = Path(config["DL"]["models"]) / MODEL_ID / "best.pt"
    if model_path.exists():
        print("Loading previous best model...")
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        state_dict:dict = torch.load(model_path, map_location=DEVICE)
        #print(state_dict.keys())

    # Predicitions
    predictions:Tensor = model(batch["images"].to(DEVICE),batch["features"].to(DEVICE))
    print(predictions.shape)

    optimizer:torch.optim.Adam = torch.optim.Adam(model.parameters(), lr=1e-4)
    criterion:nn.Module = nn.MSELoss() # nn.L1Loss() or nn.HuberLoss()

    # Verification of loss
    loss:Tensor = criterion(predictions.squeeze(),batch["target"].to(DEVICE))
    print(loss.item())

    # Verification of gradient
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    print("Gradient OK")

    # Sample for verification
    train_model(model=model,train_loader=train_loader,
                test_loader=test_loader,optimizer=optimizer,
                criterion=criterion,n_epochs=N_EPOCHS,n_exp=exp_number())
    print(f"\nModel type : {MODEL_ID}\n")
    
    # Launch command : tensorboard --logdir data/predictions/svi/experiments
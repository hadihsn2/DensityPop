"""
deep_learning.py

Main pipeline for DL analysis
"""
import yaml
with open("config/svi_config.yaml", "r") as file:
    config = yaml.safe_load(file) 

import os
import random
from typing import Dict, List
from abc import ABC, abstractmethod
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, r2_score
import torch
import torch.nn as nn
from torch import Tensor
from torchvision.models import vit_b_16, ViT_B_16_Weights
from torch.utils.data import DataLoader
#from vit_pytorch import ViT
from step_3_modelisation.svi.data_loader import DLDataLoader
from cnn_backbone import ResNet18Backbone
from torch.utils.tensorboard import SummaryWriter

# Variables from config file
PANO_PATH:Path = config["DL"]["dl_path"]
TABULAR_PATH:Path = config["DL"]["tabular_path"]
MODE:str = config["DL"]["mode"]
RANDOM_STATE = config["DL"]["random_state"]
SEED_INIT = config["DL"].get("seed_init", 42) 
BASE_WIDTH = config["DL"]["backbone"].get("base_width", 64)
TEST_SIZE = config["DL"]["test_size"]
VAL_SIZE = config["DL"]["val_size"]
PATIENCE_SIZE = config["DL"]["patience"]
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

def exp_number() -> int:
    path = Path(config["DL"]["experiments"])
    if not path.exists():
        return 1
    list_files = os.listdir(path)
    if not list_files:
        return 1
    all_digits = []
    for file_name in list_files:
        digits = [int(x) for x in file_name.split("_") if x.isdigit()]
        all_digits.extend(digits)
    return max(all_digits) + 1 if all_digits else 1
    
def create_wanted_directories(list_dir:List[str])->None:
    """Creates wanted directories for results"""
    for dir in list_dir:
        Path(dir).mkdir(parents=True,exist_ok=True)
        continue

def only_zones_with_svi()->List[str]:
    """Returns a list of zones having SVI"""
    all_files_names:List[str]|None = os.listdir(PANO_PATH)
    #print(len(all_files_names))
    zones_of_interest:List[str] = []
    for index in range(len(all_files_names)):
        if "iris_" in all_files_names[index]:
            zone_code:List[str] = [str(x) for x in all_files_names[index].split("_") if x.isdigit()]
            zones_of_interest.append(zone_code[0])
    #print(len(zones_of_interest))
    df:pd.DataFrame = pd.DataFrame({'zone_id':zones_of_interest})
    df.to_csv("data/cleaned/list_iris_with_images.csv",index=False)
    return zones_of_interest
        
def load_split_data()-> tuple[pd.DataFrame,pd.DataFrame,pd.DataFrame]:
    """Loads either the train data or the test data"""
    df:pd.DataFrame = pd.read_parquet(TABULAR_PATH)
    df["zone_id"] = df["zone_id"].astype(str)
    #print(len(df))
    #print(len(only_zones_with_svi()))
    mask = df["zone_id"].isin(only_zones_with_svi())
    #print("len mask :", len(mask[mask==True]))
    df = df[mask].reset_index(drop=True)
    df = df.fillna(0)
    """
    X:np.ndarray = df.drop(columns=["zone_id", "pop_density"]).values.astype(np.float32)
    Y:np.ndarray = df["density"].values.astype(np.float32).reshape((-1,1))
    """

    df["department"] = df["dep"]

    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    train_idx, test_idx = next(splitter.split(df, groups=df["department"]))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    splitter = GroupShuffleSplit(n_splits=1, test_size=VAL_SIZE, random_state=RANDOM_STATE)
    train_id, val_id = next(splitter.split(train_df, groups=train_df["department"]))
    val_df = train_df.iloc[val_id].reset_index(drop=True)    
    train_df = train_df.iloc[train_id].reset_index(drop=True)

    #print("Nombre total :", len(df))
    print("Length train set :", len(train_df))
    print("Length val set :", len(val_df))
    print("Length test set :", len(test_df))
    
    """
    print("TRAIN")
    print(train_df["pop_density"].describe())

    print("TEST")
    print(test_df["pop_density"].describe())
    """
    return train_df.reset_index(drop=True),val_df.reset_index(drop=True), test_df.reset_index(drop=True)

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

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
                                       "dinov2": DinoBackbone,
                                       "resnet18": ResNet18Backbone} # add backbones types if needed

def load_model(model_name: str) -> Backbone:
    if model_name not in BACKBONES:
        raise ValueError(f"Unknown backbone: {model_name}")
    if model_name == "resnet18":
        return ResNet18Backbone(base_width=BASE_WIDTH)
    return BACKBONES[model_name]()
    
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
            if BASE_MODEL_NAME == "vit_b16":
                for parameter in self.backbone.model.encoder.layers[-2:].parameters():
                    parameter.requires_grad = True
            elif BASE_MODEL_NAME == "dinov2":
                pass

        self.image_embedding_dim:int = self.backbone.embedding_dim
        self.image_pooling:ImagePooling = ImagePooling(method=POOLING,embedding_dim=self.image_embedding_dim)

        input_dim:int = 128
        if self.use_images:
            input_dim += self.image_embedding_dim 
            self.final_mlp:nn.Sequential = nn.Sequential(
                        nn.Linear(input_dim, 256), nn.ReLU(), nn.Dropout(0.3),
                        nn.Linear(256, 64), nn.ReLU(), nn.Dropout(0.2),
                        nn.Linear(64, 1))
        else:
            self.final_mlp:nn.Sequential = nn.Sequential(
                                    nn.Linear(input_dim, 256),
                                    nn.ReLU(), nn.Dropout(0.3),
                                    nn.Linear(256, 64),
                                    nn.ReLU(),nn.Dropout(0.2),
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
                       criterion:nn.Module) -> tuple[float,float,float,float,float]:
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
    """
    print("\nTargets:")
    print(" min =", np.min(all_targets))
    print(" max =", np.max(all_targets))
    print(" mean =", np.mean(all_targets))
    print(" std =", np.std(all_targets),"\n")

    print("\nPredictions:")
    print(" min =", np.min(all_predictions))
    print(" max =", np.max(all_predictions))
    print(" mean =", np.mean(all_predictions))
    print(" std =", np.std(all_predictions),"\n")
    """
    validation_loss = validation_loss / len(dataloader)
    r2_log:float = r2_score(all_targets, all_predictions)
    mae_log:float = mean_absolute_error(all_targets, all_predictions)

    targets_real = np.expm1(all_targets)
    predictions_real = np.expm1(all_predictions)
    r2_real = r2_score(targets_real, predictions_real)
    mae_real = mean_absolute_error(targets_real, predictions_real)
    return validation_loss, mae_log, r2_log, r2_real, mae_real

def evaluate_on_test(model: PopulationDensityModel,
                      test_loader: DataLoader,
                      criterion: nn.Module) -> None:
    """Loads the best model saved and evaluates it once on test set"""
    model_path = Path(config["DL"]["models"]) / MODEL_ID / "best.pt"
    if not model_path.exists():
        raise FileNotFoundError(
            f"No model trained for {model_path}. You should first train"
        )
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.to(DEVICE).eval()

    test_loss, mae_log, r2_log, r2_real, mae_real = validate_one_epoch(model, test_loader, criterion)

    print("\nFinal evaluation on the test set")
    print(f"Test loss = {test_loss:.4f}")
    print(f"R2 log = {r2_log:.4f}")
    print(f"MAE log = {mae_log:.4f}")
    print(f"R2 real  = {r2_real:.4f}")
    print(f"MAE real = {mae_real:.4f}")

    results_dir = Path(config["DL"]["experiments"]) / MODEL_ID
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "test_results.yaml", "w") as file:
        yaml.dump({
            "test_loss": float(test_loss),
            "r2": float(r2_log),
            "mae": float(mae_log),
        }, file)

def train_model(model:PopulationDensityModel,
                train_loader:DataLoader,
                val_loader:DataLoader,
                optimizer:torch.optim.Optimizer,
                criterion:nn.Module,
                n_epochs:int,
                n_exp:int,
                patience: int) -> None:
    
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

    epochs_without_improvement = 0
    for epoch in range(n_epochs):
        train_loss:float = train_one_epoch(model,
                                           train_loader,
                                           optimizer,
                                           criterion)
        val_loss, mae_log, r2_log, r2_real, mae_real = validate_one_epoch(model,
                                                val_loader,
                                                criterion)
        print(f"Epoch {epoch+1}/{n_epochs}")
        print(f"Train={train_loss:.4f}")
        print(f"Val={val_loss:.4f}")
        print(f"MAE_log={mae_log:.4f}")
        print(f"R2_log={r2_log:.4f}")
        print(f"MAE_real={mae_real:.4f}")
        print(f"R2_real={r2_real:.4f}")
        metrics_row:Dict = {"epoch": int(epoch), 
                            "train_loss": float(train_loss), 
                            "val_loss": float(val_loss), 
                            "mae_log": float(mae_log), 
                            "r2_log": float(r2_log),
                            "mae_real": float(mae_real),
                            "r2_real": float(r2_real)}
        list_metrics.append(metrics_row)

        if val_loss < best_val_loss:   
            best_val_loss = val_loss
            epochs_without_improvement = 0
            torch.save(model.state_dict(),existing_model_dir / "best.pt")
            model_dir:Path = results_dir / f"best_epoch.pt"
            torch.save(model.state_dict(),model_dir)
            best_info:Dict = {"val_loss": float(val_loss),
                            "epoch": int(epoch),
                            "mae_log": float(mae_log),
                            "r2_log": float(r2_log),
                            "mae_real": float(mae_real),
                            "r2_real": float(r2_real),
                            "nb_experiment": int(n_exp)}
            with open(info_path,"w") as file:
                yaml.dump(best_info,file)
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= patience:
            print(f"Early stopping activated at epoch {epoch+1} (patience={patience})")
            break

        # Add metrics into Tensor Board
        writer.add_scalar("Loss/train",train_loss,epoch)
        writer.add_scalar("Loss/val",val_loss,epoch)
        writer.add_scalar("mae_log", mae_log, epoch)
        writer.add_scalar("R2_log",r2_log,epoch)
        writer.add_scalar("mae_real", mae_real, epoch)
        writer.add_scalar("R2_real", r2_real,epoch)
    writer.close()
    metrics_df:pd.DataFrame = pd.DataFrame(list_metrics)
    # Saving results in the created directory
    metrics_dir:Path = results_dir / f"metrics.csv"
    metrics_df.to_csv(metrics_dir, index=False)
    config_dir:Path = results_dir / f"config.yaml"
    with open(config_dir,"w") as file:
        yaml.dump(config["DL"],file)
    
if __name__=="__main__":
    print(f"\n\nModel type : {MODEL_ID}")
    print(f"Batch size : {BATCH_SIZE}")
    print(f"Mode : {MODE}")
    print(f"Base width : {BASE_WIDTH}")
    print(f"Seed_init : {SEED_INIT}")
    print(f"Freeze ? : {FREEZE_BACKBONE}")
    print(f"Images size : {SIZE_IMAGE}\n\n")

    create_wanted_directories(LIST_DIR)
    train_tabular_data,val_tabular_data,test_tabular_data = load_split_data()
    
    train_dataset:DLDataLoader = DLDataLoader(train_tabular_data,str(PANO_PATH),config, mode="train")

    # print(len(train_dataset)) # 14282

    # Sample for verification
    #sample:Dict[str,Tensor] = train_dataset[0]
    #print(sample["images"].shape)
    #print(sample["features"].shape)
    #print(sample["target"].shape)

    test_dataset:DLDataLoader = DLDataLoader(test_tabular_data,str(PANO_PATH),config, mode="test") 
    val_dataset:DLDataLoader = DLDataLoader(val_tabular_data,str(PANO_PATH),config, mode="val") 
    train_loader:DataLoader = DataLoader(dataset=train_dataset, 
                                         batch_size=BATCH_SIZE,
                                         shuffle=True,
                                         num_workers=0,
                                         pin_memory=True)
    # For verification
    #batch:Dict[str, Tensor] = next(iter(train_loader))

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
    val_loader:DataLoader = DataLoader(dataset=val_dataset, 
                                             batch_size=BATCH_SIZE,
                                             shuffle=False,
                                             num_workers=0,
                                             pin_memory=True)

    # Verification if pytorch uses GPU
    #print(DEVICE) # returns cuda
    #print(torch.cuda.is_available()) # True
    #print(torch.cuda.device_count()) # 1
    
    set_seed(SEED_INIT)
    backbone:Backbone = load_model(BASE_MODEL_NAME)
    model:PopulationDensityModel = PopulationDensityModel(backbone=backbone, n_features=train_dataset.features.shape[1],use_images=USE_IMAGES)
    model = model.to(DEVICE)

    criterion:nn.Module = nn.MSELoss() # nn.L1Loss() or nn.HuberLoss()

    if MODE == "train":
        # Is there an existing model?
        model_path:Path = Path(config["DL"]["models"]) / MODEL_ID / "best.pt"
        if model_path.exists():
            try:
                model.load_state_dict(torch.load(model_path, map_location=DEVICE))
                print("Loading previous best model...")
            except RuntimeError as e:
                print(f"Impossible to load the existing checkpoint (incompatible architecture) : {e}")
                print("New initiation for training")
            #state_dict:dict = torch.load(model_path, map_location=DEVICE)
            #print(state_dict.keys())

        optimizer:torch.optim.Adam = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)

        train_model(model=model,train_loader=train_loader,
                        val_loader=val_loader,optimizer=optimizer,
                        criterion=criterion,n_epochs=N_EPOCHS,n_exp=exp_number(),
                        patience=PATIENCE_SIZE)
    elif MODE == "test":
        evaluate_on_test(model, test_loader, criterion)

    else:
        raise ValueError(f"Unknown mode: {MODE}. Yo should select either 'train' or 'test'.")

    # Launch command : tensorboard --logdir data/predictions/svi/experiments
    
    
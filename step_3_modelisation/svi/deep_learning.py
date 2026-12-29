"""
deep_learning.py

Main pipeline for DL analysis
"""

import os
import yaml

CONFIG_PATH = os.environ.get("SVI_CONFIG", "config/svi_config.yaml")
with open(CONFIG_PATH, "r") as file:
    config = yaml.safe_load(file)

import random
from typing import Dict, List
from abc import ABC, abstractmethod
from pathlib import Path
import json
import numpy as np
import pandas as pd
import geopandas as gpd
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error,r2_score
import torch
import torch.nn as nn
from torch import Tensor
from torchvision.models import vit_b_16, ViT_B_16_Weights
from torch.utils.data import DataLoader
#from vit_pytorch import ViT
from data_loader import DLDataLoader
from cnn_backbone import ResNet18Backbone
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime
import time

# Variables from config file
PANO_PATH:Path = config["DL"]["dl_path"]
TABULAR_PATH:Path = config["DL"]["tabular_path"]
VARIABLES_TO_KEEP=config["features_keep"]
IRIS_TO_KEEP=config["acquisition"]["svi"]["iris_to_keep"]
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
USE_TABULAR:bool = config["DL"]["use_tabular"]
LIST_DIR:List[str] = [config["DL"]["models"],
                      config["DL"]["experiments"]]
BASE_MODEL_NAME:str = config["DL"]["backbone"]["name"]
POOLING:str = config["DL"]["backbone"]["pooling"]
FREEZE_BACKBONE:bool = config["DL"]["backbone"]["freeze"]
SIZE_IMAGE:int = config["DL"]["size_image"]
SEED : int = config["DL"]["seed_init"]
DEVICE:torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

modalities: List[str] = []

if USE_TABULAR and USE_IMAGES:
    modalities.append("tabular_images")
    if BASE_MODEL_NAME == "resnet18":
        modalities.append(f"{BASE_MODEL_NAME}_{BASE_WIDTH}_{POOLING}")
    else:
        modalities.append(f"{BASE_MODEL_NAME}_{POOLING}")
elif USE_TABULAR:
    modalities.append("tabular")
elif USE_IMAGES:
    modalities.append("images")
    if BASE_MODEL_NAME == "resnet18":
        modalities.append(f"{BASE_MODEL_NAME}_{BASE_WIDTH}_{POOLING}")
    else:
        modalities.append(f"{BASE_MODEL_NAME}_{POOLING}")
else:
    raise ValueError("At least one modality must be enabled (images or tabular data)")

MODEL_ID: str = "_".join(modalities)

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
    for folder in Path(PANO_PATH).glob("iris_*"):
        image_paths = list(folder.glob("*.jpg"))
        if len(image_paths) == 8:
            zone_code = folder.name.replace("iris_", "")
            zones_of_interest.append(zone_code)
    #print(len(zones_of_interest))
    df:pd.DataFrame = pd.DataFrame({'zone_id':zones_of_interest})
    df.to_csv("data/cleaned/list_iris_with_images.csv",index=False)
    return zones_of_interest
        
def load_split_data()-> tuple[pd.DataFrame,pd.DataFrame,pd.DataFrame]:
    """Loads either the train data or the test data"""
    df:pd.DataFrame = pd.read_parquet(TABULAR_PATH, columns=VARIABLES_TO_KEEP)
    df["zone_id"] = df["zone_id"].astype(str)
    uu_mapping = pd.read_parquet(IRIS_TO_KEEP)
    uu_mapping["NE_ID"] = uu_mapping["NE_ID"].astype(str)  
    uu_mapping = uu_mapping.drop(columns=["geometry", "geometry_bbox"])
    df = df.merge(uu_mapping[["NE_ID", "UU2020"]],left_on="zone_id",right_on="NE_ID", how="inner", validate="one_to_one")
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

    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    train_idx, test_idx = next(splitter.split(df, groups=df["UU2020"]))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    splitter = GroupShuffleSplit(n_splits=1, test_size=VAL_SIZE, random_state=RANDOM_STATE)
    train_id, val_id = next(splitter.split(train_df, groups=train_df["UU2020"]))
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

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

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
        self.embedding_dim = 384
        self.model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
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
    def __init__(self, backbone:Backbone, n_features:int, 
                 use_images:bool=False, use_tabular:bool=True)->None:
        
        super().__init__()

        self.use_images:bool = use_images
        self.use_tabular:bool = use_tabular

        if not self.use_images and not self.use_tabular:
            raise ValueError("At least one modality must be enabled")
        
        if self.use_tabular:
            self.tabular_mlp: nn.Sequential = nn.Sequential(
                nn.Linear(n_features, 64),
                nn.ReLU(),
                nn.Linear(64, 128),
                nn.ReLU()
            )
        
        self.backbone:Backbone = backbone
        if self.use_images:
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

        input_dim:int = 0
        if self.use_images:
            input_dim += self.image_embedding_dim
        if self.use_tabular:
            input_dim += 128

        self.final_mlp:nn.Sequential = nn.Sequential(
                                    nn.Linear(input_dim, 256),
                                    nn.ReLU(), nn.Dropout(0.3),
                                    nn.Linear(256, 64),
                                    nn.ReLU(),nn.Dropout(0.2),
                                    nn.Linear(64,1))                
        
    def forward(self, images: Tensor, features: Tensor) -> Tensor:
        embeddings: List[Tensor] = []

        # Image branch
        if self.use_images:

            batch_size: int = images.shape[0]

            images = images.view(
                batch_size * 8,
                3,
                SIZE_IMAGE,
                SIZE_IMAGE
            )

            image_embeddings: Tensor = self.backbone(images)

            image_embeddings = image_embeddings.view(
                batch_size,
                8,
                self.image_embedding_dim
            )

            pooled_image_embedding: Tensor = self.image_pooling(
                image_embeddings
            )

            embeddings.append(pooled_image_embedding)

        # Tabular branch
        if self.use_tabular:

            tabular_embedding: Tensor = self.tabular_mlp(features)

            embeddings.append(tabular_embedding)

        # Fusion of available modalities
        if len(embeddings) == 1:
            fusion_embedding: Tensor = embeddings[0]
        else:
            fusion_embedding: Tensor = torch.cat(
                embeddings,
                dim=1
            )

        prediction: Tensor = self.final_mlp(fusion_embedding)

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
        loss:Tensor = criterion(predictions.squeeze(-1), targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    epoch_loss:float = running_loss / len(dataloader)
    return epoch_loss

def validate_one_epoch(model:PopulationDensityModel,
                       dataloader:DataLoader,
                       criterion:nn.Module) -> tuple[float,float,float, float]:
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
            loss:Tensor = criterion(predictions.squeeze(-1), targets)
            validation_loss += loss.item()
            all_predictions.extend(predictions.squeeze(-1).detach().cpu().numpy().tolist())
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
    all_predictions_original: np.ndarray = np.expm1(all_predictions)
    all_targets_original: np.ndarray = np.expm1(all_targets)

    validation_loss = validation_loss / len(dataloader)
    r2:float = r2_score(all_targets_original, all_predictions_original)
    mae:float = mean_absolute_error(all_targets_original, all_predictions_original)
    rmse: float = np.sqrt(
        mean_squared_error(all_targets_original, all_predictions_original)
    )

    return validation_loss, mae, r2, rmse

def evaluate_on_test(model: PopulationDensityModel,test_loader: DataLoader,
                     criterion: nn.Module) -> None:

    model_path = (
        Path(config["DL"]["models"])
        / MODEL_ID
        / f"seed_{SEED_INIT}"
        / "best.pt")

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.to(DEVICE).eval()

    all_predictions_log = []
    all_targets_log = []

    test_loss = 0.0

    with torch.no_grad():
        for batch in test_loader:

            batch = batch_to_device(batch, DEVICE)

            predictions = model(
                batch["images"],
                batch["features"]).squeeze(-1)

            targets = batch["target"]

            loss = criterion(predictions, targets)
            test_loss += loss.item()

            all_predictions_log.extend(
                predictions.cpu().numpy().tolist())

            all_targets_log.extend(
                targets.cpu().numpy().tolist())

    y_pred_log = np.array(all_predictions_log)
    y_true_log = np.array(all_targets_log)

    # Inverse transformation
    with np.errstate(over="ignore"):
        y_pred = np.expm1(y_pred_log)

    y_true = np.expm1(y_true_log)

    # Metrics
    test_loss /= len(test_loader)
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    print(f"Test loss = {test_loss:.4f}")
    print(f"R2 = {r2:.4f}")
    print(f"MAE = {mae:.4f}")
    print(f"RMSE = {rmse:.4f}")

    # Save predictions
    test_df = test_loader.dataset.df.reset_index(drop=True)

    predictions_df = pd.DataFrame({
        "zone_id": test_df["zone_id"],
        "y_true_log": y_true_log,
        "y_pred_log": y_pred_log,
        "y_true": y_true,
        "y_pred": y_pred
    })

    results_dir = (
        Path(config["DL"]["experiments"])
        / MODEL_ID
        / f"seed_{SEED_INIT}"
    )

    results_dir.mkdir(parents=True, exist_ok=True)

    predictions_df.to_csv(
        results_dir / "test_predictions.csv",
        index=False
    )

    print(f"Predictions saved in: {results_dir}")

    

def sync_gpu():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def train_model(model:PopulationDensityModel,
                train_loader:DataLoader,
                val_loader:DataLoader,
                optimizer:torch.optim.Optimizer,
                criterion:nn.Module,
                n_epochs:int,
                n_exp:int,
                patience: int) -> None:
    
    """
    existing_model_dir:Path = Path(config["DL"]["models"]) / MODEL_ID
    existing_model_dir.mkdir(parents=True, exist_ok=True)
    
    if info_path.exists():
        with open(info_path, "r") as file:
            best_info:Dict = yaml.safe_load(file)
        best_val_loss:float = best_info["val_loss"]
    else:
        best_val_loss = np.inf
    """
    existing_model_dir: Path = (Path(config["DL"]["models"])/ MODEL_ID / f"seed_{SEED_INIT}")
    existing_model_dir.mkdir(parents=True, exist_ok=True)
    info_path:Path = existing_model_dir / "info.yaml"
    best_val_loss:float = np.inf
    metrics_row:Dict = {} #{"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "mae": mae, "r2": r2}
    list_metrics:List[Dict] = []
    # Directory path for all sort of results
    """
    results_dir:Path =  Path(RESULTS_DIR) / Path(MODEL_ID) / f"exp_{n_exp}"
    """
    results_dir: Path = (Path(RESULTS_DIR) / MODEL_ID / f"seed_{SEED_INIT}")
    results_dir.mkdir(parents=True, exist_ok=True)
    writer:SummaryWriter = SummaryWriter(results_dir) # Tensor Board

    start_training = time.perf_counter()
    start_datetime = datetime.now()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    epochs_completed = 0

    epochs_without_improvement = 0
    for epoch in range(n_epochs):
        sync_gpu()
        start_epoch = time.perf_counter()
        train_loss:float = train_one_epoch(model,
                                           train_loader,
                                           optimizer,
                                           criterion)
        val_loss, mae, r2, rmse = validate_one_epoch(model,
                                                val_loader,
                                                criterion)

        sync_gpu()
        epoch_time = time.perf_counter() - start_epoch
        epochs_completed += 1
        print(f"Epoch time: {epoch_time:.2f} seconds")

        print(f"Epoch {epoch+1}/{n_epochs}")
        print(f"Train={train_loss:.4f}")
        print(f"Val={val_loss:.4f}")
        print(f"MAE={mae:.4f}")
        print(f"R2={r2:.4f}")
        print(f"RMSE={rmse:.4f}")
        metrics_row:Dict = {"epoch": int(epoch), 
                            "train_loss": float(train_loss), 
                            "val_loss": float(val_loss), 
                            "mae": float(mae), 
                            "r2": float(r2),
                            "rmse": float(rmse)}
        list_metrics.append(metrics_row)

        if val_loss < best_val_loss:   
            best_val_loss = val_loss
            epochs_without_improvement = 0
            torch.save(model.state_dict(),existing_model_dir / "best.pt")
            model_dir:Path = results_dir / f"best_epoch.pt"
            torch.save(model.state_dict(),model_dir)
            best_info:Dict = {"val_loss": float(val_loss),
                            "epoch": int(epoch),
                            "mae": float(mae),
                            "r2": float(r2),
                            "rmse": float(rmse),
                            "nb_experiment": int(n_exp)}
            with open(info_path,"w") as file:
                yaml.dump(best_info,file)
        else:
            epochs_without_improvement += 1

        # Add metrics into Tensor Board
        writer.add_scalar("Loss/train",train_loss,epoch)
        writer.add_scalar("Loss/val",val_loss,epoch)
        writer.add_scalar("mae", mae, epoch)
        writer.add_scalar("R2",r2,epoch)
        writer.add_scalar("rmse", rmse, epoch)
        if epochs_without_improvement >= patience:
            print(f"Early stopping activated at epoch {epoch+1} (patience={patience})")
            break

    sync_gpu()
    total_training_time = time.perf_counter() - start_training
    print(f"Total training time: " f"{total_training_time / 60:.2f} minutes")  

    end_datetime = datetime.now()
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory_total = (
            torch.cuda.get_device_properties(0).total_memory / 1024**3
        )
        gpu_memory_peak = (
            torch.cuda.max_memory_allocated() / 1024**3
        )
    else:
        gpu_name = "CPU"
        gpu_memory_total = 0
        gpu_memory_peak = 0

    mean_epoch_time = (
    total_training_time / epochs_completed
    if epochs_completed > 0 else 0)
    # File following the training information
    info_file = results_dir / "training_info.txt"

    with open(info_file, "a", encoding="utf-8") as f:
        f.write("\n====================================\n")
        f.write(f"Model: {MODEL_ID}\n")
        f.write(f"Start: {start_datetime}\n")
        f.write(f"End: {end_datetime}\n")
        f.write(f"Duration: {total_training_time / 60:.2f} minutes\n")
        f.write(f"Epochs completed: {epochs_completed}\n")
        f.write(f"Average epoch time: {mean_epoch_time:.2f} seconds\n")
        f.write(f"PyTorch version: {torch.__version__}\n")
        f.write(f"CUDA version: {torch.version.cuda}\n")
        f.write(f"Device: {gpu_name}\n")
        f.write(f"GPU total memory: {gpu_memory_total:.2f} GB\n")
        f.write(f"GPU peak memory used: {gpu_memory_peak:.2f} GB\n")
        f.write(f"Batch size: {BATCH_SIZE}\n")
        f.write(f"Seed: {SEED_INIT}\n")
        f.write("====================================\n")

    print(f"Training information saved to: {info_file}")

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
    model:PopulationDensityModel = PopulationDensityModel(backbone=backbone, n_features=train_dataset.features.shape[1],
                                                          use_images=USE_IMAGES,use_tabular=USE_TABULAR)
    model = model.to(DEVICE)

    criterion:nn.Module = nn.HuberLoss(delta=0.1) # nn.MSELoss() nn.L1Loss() or nn.HuberLoss()

    if MODE == "train":
        """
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
        """
        trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer:torch.optim.Adam = torch.optim.Adam(trainable_parameters, lr=1e-4, weight_decay=1e-4)

        train_model(model=model,train_loader=train_loader,
                        val_loader=val_loader,optimizer=optimizer,
                        criterion=criterion,n_epochs=N_EPOCHS,n_exp=exp_number(),
                        patience=PATIENCE_SIZE)
    elif MODE == "test":
        evaluate_on_test(model, test_loader, criterion)

    else:
        raise ValueError(f"Unknown mode: {MODE}. Yo should select either 'train' or 'test'.")

    # Launch command : tensorboard --logdir data/predictions/svi/experiments
    
    
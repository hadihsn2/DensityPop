"""
deep_learning.py

Main pipeline for DL analysis
"""

from typing import Dict, List
from pathlib import Path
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

import yaml
with open("config/svi_config.yaml", "r") as file:
    config = yaml.safe_load(file) 

# Loading and splitting data
PANO_PATH:Path = config["DL"]["dl_path"]
CSV_PATH:Path = config["DL"]["csv_path"]
MODE:str = config["DL"]["mode"]
RANDOM_STATE = config["DL"]["random_state"]
TEST_SIZE = config["DL"]["test_size"]
WEIGHTS = ViT_B_16_Weights.IMAGENET1K_V1
BATCH_SIZE = config["DL"]["batch_size"]

def load_split_data()-> tuple[pd.DataFrame,pd.DataFrame]:
    """Loads either the train data or the test data"""
    df:pd.DataFrame = pd.read_csv(CSV_PATH)
    """
    X:np.ndarray = df.drop(columns=["id_iris", "density", "mode"]).values.astype(np.float32)
    Y:np.ndarray = df["density"].values.astype(np.float32).reshape((-1,1))
    """
    train_df, test_df = train_test_split(df, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    return train_df, test_df
    """
    if MODE == "train":
        return train_df.reset_index(drop=True)
    elif MODE == "test":
        return test_df.reset_index(drop=True)
    else :
        raise ValueError(f"{MODE} is not correct, enter 'train' or 'test'")
    """

class ImageAttentionPooling(nn.Module):
    """Transforms 8 image embeddings into 1 embedding"""
    def __init__(self, embedding_dim:int) -> None:
        super().__init__()
        self.attention:nn.Linear = nn.Linear(embedding_dim, 1)

    def forward(self, image_embeddings:Tensor)->Tensor:
        attention_scores:Tensor = self.attention(image_embeddings)
        attention_weights:Tensor = torch.softmax(attention_scores,dim=1)
        weighted_embeddings:Tensor = image_embeddings * attention_weights
        pooled_embedding:Tensor = weighted_embeddings.sum(dim=1)
        return pooled_embedding

class PopulationDensityModel(nn.Module):
    """Class manages different data to population density prediction"""
    def __init__(self, n_features:int)->None:
        
        super().__init__()

        self.tabular_mlp:nn.Sequential = nn.Sequential(
            nn.Linear(n_features,64),
            nn.ReLU(),
            nn.Linear(64,128),
            nn.ReLU())
        
        self.vit_model:nn.Module = vit_b_16(weights=WEIGHTS)
        for parameter in self.vit_model.parameters():
            parameter.requires_grad = False
        self.vit_model.heads = nn.Identity()

        self.image_embedding_dim:int = 768
        self.image_pooling = ImageAttentionPooling(embedding_dim=self.image_embedding_dim)
        
        self.final_mlp:nn.Sequential = nn.Sequential(
            nn.Linear(self.image_embedding_dim + 128, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64,1))        
        
    def forward(self, images:Tensor, features:Tensor)->Tensor:
        batch_size:int = images.shape[0] 
        images = images.view(batch_size * 8, 3, 224, 224)
        image_embeddings:Tensor = self.vit_model(images)
        image_embeddings = image_embeddings.view(batch_size, 8,768)
        pooled_image_embedding:Tensor = self.image_pooling(image_embeddings)
        tabular_embedding:Tensor = self.tabular_mlp(features)
        fusion_embedding:Tensor = (torch.cat([pooled_image_embedding,
                                              tabular_embedding], dim=1))
        prediction:Tensor = self.final_mlp(fusion_embedding)
        return prediction
    
def train_one_epoch(model:PopulationDensityModel,
                    dataloader:DataLoader,
                    optimizer:torch.optim.Optimizer,
                    criterion:nn.Module) -> float:
    """Trains model for 1 epoch only on the train set"""
    model.train()
    running_loss:float = 0.0
    for batch in dataloader:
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
    model.eval()
    validation_loss:float = 0.0
    all_predictions:List[float] = []
    all_targets:List[float] = []
    with torch.no_grad():
        for batch in dataloader:
            images:Tensor = batch["images"]
            features:Tensor = batch["features"]
            targets:Tensor = batch["target"]
            predictions:Tensor = model(images,features)
            loss:Tensor = criterion(predictions.squeeze(), targets)
            validation_loss += loss.item()
            all_predictions.extend(predictions.squeeze().cpu().numpy().tolist())
            all_targets.extend(targets.cpu().numpy().tolist())
    validation_loss = validation_loss / len(dataloader)
    r2:float = r2_score(all_targets, all_predictions)
    mae:float = mean_absolute_error(all_targets, all_predictions)
    return validation_loss, mae, r2

def train_model(model:PopulationDensityModel,
                train_loader:DataLoader,
                test_loader:DataLoader,
                optimizer:torch.optim.Optimizer,
                criterion:nn.Module,
                n_epochs:int) -> None:
    best_val_loss:float = np.inf
    for epoch in range(n_epochs):
        train_loss:float = train_one_epoch(model,
                                           train_loader,
                                           optimizer,
                                           criterion)
        val_loss:float
        mae:float
        r2:float
        val_loss, mae, r2 = validate_one_epoch(model,
                                                test_loader,
                                                criterion)
        print(f"Epoch {epoch+1}/{n_epochs}")
        print(f"Train={train_loss:.4f}")
        print(f"Val={val_loss:.4f}")
        print(f"MAE={mae:.4f}")
        print(f"R2={r2:.4f}")
        if val_loss < best_val_loss:   
            best_val_loss = val_loss
            torch.save(model.state_dict(),config['DL']['best_model_output'])        

if __name__=="__main__":
    train_tabular_data,test_tabular_data = load_split_data()
    train_dataset:DLDataLoader = DLDataLoader(train_tabular_data,str(PANO_PATH),config)
    test_dataset:DLDataLoader = DLDataLoader(test_tabular_data,str(PANO_PATH),config) 
    train_loader:DataLoader = DataLoader(dataset=train_dataset, 
                                         batch_size=BATCH_SIZE,
                                         shuffle=True)
    test_loader:DataLoader = DataLoader(dataset=test_dataset, 
                                         batch_size=BATCH_SIZE,
                                         shuffle=False)
    model:PopulationDensityModel = PopulationDensityModel(n_features=train_dataset.features.shape[1])
    optimizer:torch.optim.Adam = torch.optim.Adam(model.parameters(), lr=1e-4)
    criterion:nn.Module = nn.MSELoss() # nn.L1Loss() or nn.HuberLoss()
    train_model(model=model,train_loader=train_loader,test_loader=test_loader,optimizer=optimizer,criterion=criterion,n_epochs=50)
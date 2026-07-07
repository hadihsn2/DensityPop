import os
import glob
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
import geopandas as gpd
import rasterio
from PIL import Image

class MultiModalDataset(Dataset):
    def __init__(self, 
                 gpkg_path, 
                 aerial_dir, 
                 pano_dir, 
                 mode='train',
                 transform=None,
                 aerial_size=64,
                 pano_size=512):
        """
        Args:
            gpkg_path: Path to benchmark_dataset-time_series.gpkg
            aerial_dir: Dir with extracted aerial patches (.tif)
            pano_dir: Dir with extracted Panoramax photos (.jpg)
            mode: 'train', 'test', or 'all' to filter samples by the 'set' column
        """
        print(f"Initializing MultiModalDataset in {mode} mode...")
        self.aerial_dir = aerial_dir
        self.pano_dir = pano_dir
        self.aerial_size = aerial_size
        self.pano_size = pano_size
        self.mode = mode
        
        # 1. Load data from GPKG
        print("  - Loading GPKG metadata...")
        # We load everything first to get the absolute indices correct
        full_gdf = gpd.read_file(gpkg_path)
        
        # Identify modality columns
        self.ps_cols = sorted([c for c in full_gdf.columns if c.startswith('PS_')])
        self.s2_cols = sorted([c for c in full_gdf.columns if c.startswith('S2_')])
        
        # Label encoding (Use full unique set for consistency across train/test)
        self.classes = sorted(full_gdf['true_species'].unique())
        self.class_to_idx = {cls: i for i, cls in enumerate(self.classes)}
        
        # 1. Pre-extract data into numpy arrays for speed (avoiding slow Pandas indexing in __getitem__)
        print("  - Pre-caching time-series and metadata...")
        self.s2_raw = full_gdf[self.s2_cols].values.astype(np.float32)
        self.ps_raw = full_gdf[self.ps_cols].values.astype(np.float32)
        self.labels_raw = np.array([self.class_to_idx[s] for s in full_gdf['true_species']])
        self.species_names_raw = full_gdf['true_species'].values
        self.set_names_raw = full_gdf['set'].values
        self.tree_ids_raw = full_gdf['tree_id-num_arbre'].values.astype(str)
        
        # 2. Strict Filtering & Mode Selection
        print(f"  - Performing strict data filtering (mode={mode})...")
        self.indices = []
        for i in range(len(full_gdf)):
            # Mode filter
            if mode != 'all' and self.set_names_raw[i] != mode:
                continue
                
            species = self.species_names_raw[i].replace(" ", "-")
            set_name = self.set_names_raw[i]
            
            # Construct filenames using original index 'i'
            aerial_fn = f"{species}_{set_name}_{i}_aerial_64.tif"
            pano_fn = f"{species}_{set_name}_{i}.jpg"
            
            aerial_path = os.path.join(self.aerial_dir, aerial_fn)
            pano_path = os.path.join(self.pano_dir, pano_fn)
            
            if os.path.exists(aerial_path) and os.path.exists(pano_path):
                self.indices.append(i)
        
        print(f"  - Dataset ready: {len(self.indices)} valid samples.")

    def __len__(self):
        return len(self.indices)

    def _load_aerial(self, species, set_name, original_idx):
        species_slug = species.replace(" ", "-")
        filename = f"{species_slug}_{set_name}_{original_idx}_aerial_64.tif"
        path = os.path.join(self.aerial_dir, filename)
        
        with rasterio.open(path) as src:
            # Read 3 bands (NIR, R, G)
            img = src.read([1, 2, 3])
            img = img.astype(np.float32) / 255.0 # Normalize to [0,1]
            return torch.from_numpy(img)

    def _load_pano(self, species, set_name, original_idx):
        species_slug = species.replace(" ", "-")
        filename = f"{species_slug}_{set_name}_{original_idx}.jpg"
        path = os.path.join(self.pano_dir, filename)
        
        img = Image.open(path).convert('RGB')
        img = img.resize((self.pano_size, self.pano_size))
        img = np.array(img).transpose(2, 0, 1).astype(np.float32) / 255.0
        return torch.from_numpy(img)

    def __getitem__(self, i):
        original_idx = self.indices[i]
        
        species = self.species_names_raw[original_idx]
        set_name = self.set_names_raw[original_idx]
        tid = self.tree_ids_raw[original_idx]
        
        # 1. Sentinel-2
        s2_row = self.s2_raw[original_idx]
        n_s2_dates = len(self.s2_cols) // 10
        s2_tensor = torch.from_numpy(s2_row.reshape(10, n_s2_dates)).float()
        
        # 2. PlanetScope
        ps_row = self.ps_raw[original_idx]
        n_ps_dates = len(self.ps_cols) // 4
        ps_tensor = torch.from_numpy(ps_row.reshape(4, n_ps_dates)).float()
        
        # 3. Aerial
        aerial_tensor = self._load_aerial(species, set_name, original_idx)
        
        # 4. Panoramax
        pano_tensor = self._load_pano(species, set_name, original_idx)
        
        # 5. Label
        label = self.labels_raw[original_idx]
        
        return {
            "s2": s2_tensor,
            "ps": ps_tensor,
            "aerial": aerial_tensor,
            "pano": pano_tensor,
            "label": label,
            "tree_id": tid
        }

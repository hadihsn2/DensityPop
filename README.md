# Daytime Population Estimation from Street-Level Imagery and Geospatial Data

## Overview

This project investigates the use of open street-level imagery and geospatial data to estimate daytime population density at a large spatial scale.

It combines:
- **Tabular data:** socio-economic and urban indicators derived from open geospatial datasets.
- **Street-level imagery:** images collected from [Panoramax](https://panoramax.fr/).
- **Deep learning:** multimodal models combining visual and tabular representations.

The objective is to assess whether street-level imagery provides complementary information to conventional geospatial indicators for daytime population estimation.

## Study area and dataset

The study covers 75 selected cities in continental France, representing **2,398 spatial units**.

The dataset combines:

| Data source | Description |
|---|---|
| Orange | Daytime mobile phone population estimates |
| IGN BD TOPO | Building characteristics and urban structure |
| INSEE BPE | Public facilities |
| INSEE SIRENE | Business activities |
| OpenStreetMap | Road network and points of interest |
| Panoramax | Street-level imagery |

A total of **19,184 Panoramax images** were collected, corresponding to eight images per spatial unit.

The target variable is the average daytime population density (persons/km²), estimated from mobile phone data between 9:00 AM and 5:00 PM.

*Note: The original mobile phone data are proprietary and are not distributed with this repository.*

## Methodology

### Tabular features

Urban and socio-economic indicators describe:
- Building characteristics and density.
- Economic activities and employment.
- Public facilities and points of interest.
- Transport infrastructure and road networks.

An initial set of 21 indicators was reduced to 15 variables using Pearson correlation analysis (absolute correlation threshold: 0.90).

### Image processing

Eight street-level images are used to represent each spatial unit.

Images are resized to 224 × 224 pixels and normalized using ImageNet statistics. During training, data augmentation includes random horizontal flipping and color jittering.

### Model architectures

Three input configurations are investigated:

1. **Tabular-only:** an MLP processes the urban and socio-economic indicators.
2. **Image-only:** a visual backbone extracts features from Panoramax images.
3. **Multimodal:** visual and tabular representations are concatenated and processed by a fusion MLP.

Two visual backbones are compared:

- **Custom ResNet18:** trained from scratch, with a base width of 64.
- **DINOv2 ViT-S/14:** pretrained visual backbone, kept frozen during training.

Features from the eight images are aggregated using attention-based pooling.

### Training and evaluation

- Train/validation/test split: group-based split to limit spatial leakage.
- Optimizer: Adam.
- Learning rate: 1e-4.
- Weight decay: 1e-4.
- Batch size: 32.
- Maximum epochs: 120.
- Early stopping: patience of 10 epochs.
- Loss: Huber loss.
- Evaluation: 10 independent runs with different random seeds.

The target is log-transformed during training. Performance metrics are computed after returning predictions to the original population density scale.

## Results

Mean test performance across 10 runs:

| Configuration | R² | MAE | RMSE |
|---|---:|---:|---:|
| Tabular-only | 0.47 ± 0.10 | 2491.55 ± 196.08 | 4536.59 ± 434.61 |
| ResNet18 – Image-only | 0.26 ± 0.11 | 3223.38 ± 305.43 | 5350.64 ± 400.73 |
| ResNet18 – Multimodal | 0.55 ± 0.07 | 2358.26 ± 147.56 | 4155.92 ± 302.70 |
| DINOv2 – Image-only | 0.37 ± 0.09 | 2895.49 ± 139.37 | 4956.18 ± 362.40 |
| DINOv2 – Multimodal | 0.55 ± 0.05 | 2460.05 ± 105.36 | 4191.05 ± 207.53 |

The results indicate that street-level imagery provides complementary information to tabular data, increasing the mean test R² from 0.47 to 0.55.

Although DINOv2 performs better in the image-only configuration, both visual backbones achieve similar performance when combined with tabular data.

## Repository structure

```text
.
├── config/
│   └── svi_config.yaml
├── step_1_acquisition/
|   ├── osm/
│       ├── filter_osm.py
│       └── get_osm.py
|   ├── get_bpe.py
|   ├── get_iris.py
|   ├── get_sirene.py
|   ├── get_svi.py
|   ├── get_topo.py
|   └── run_acquisition.py
├── step_2_preprocessing/
|   ├── bpe/
│       ├── clean_bpe.py
│       └── features_bpe.py
|   ├── iris/
│       └── clean_iris.py
|   ├── orange/
│       ├── clean_orange_per_hour.py
│       └── clean_orange_per_day.py
|   ├── osm/
│       ├── clean_osm.py
│       └── features_osm.py
|   ├── sirene/
│       ├── clean_sirene.py
│       └── features_sirene.py
|   ├── topo/
│       ├── clean_topo.py
│       ├── merge_topo.py
│       └── features_topo.py
|   ├── variables_study/
│       ├── distribution_target.ipynb
│       └── variables_study.ipynb
│   ├── merge/
│       └── merge_data.py
│   └── run_preprocessing.py
├── step_3_modelisation/
│   ├── geostrat_split/
│       ├── data_loader.py
│       ├── features_importance.py
│       ├── geostratification.py
│       ├── random_forest.py
│       └── xgboost.py
│   ├── svi/
│       ├── deep_learning.py
│       ├── cnn_backbone.py
│       └── data_loader.py
│   ├── metrics.ipynb
│   └── run_modelisation.py
├── setup/
|   ├── create_env.py
|   └── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/hadihsn2/DensityPop
cd densityPop
```

Create and activate the Python environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Reproducibility

Experiments use fixed data partitions and multiple random seeds to assess variability in model performance.

Training configurations, model checkpoints and evaluation metrics are saved in the output directories defined in the YAML files.

## Limitations

- The number of spatial units is limited by the availability of street-level imagery.
- Mobile phone reference data are proprietary.
- The approach is evaluated on selected French cities and its transferability to other geographical contexts remains to be investigated.

## Citation

If you use this work, please cite:

**Hassan, H., Pons, A., Wenger, R., and Fujiki, K.**  
*Estimating daytime population based on open street view imagery, geospatial data and deep learning.*

[Publication details to be added when available.]

## Acknowledgements

This work was supported by the IDeX *Recherche Exploratoire* program of the University of Strasbourg.

Computational resources were provided by the High Performance Computing Center of the University of Strasbourg.

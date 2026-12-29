"""
features_importance_study.py
"""
import os
from typing import Dict, List
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from scipy.cluster.hierarchy import ward, dendrogram, fcluster
from scipy.spatial.distance import squareform
import yaml
with open("config/svi_config.yaml", "r") as file:
    config = yaml.safe_load(file) 

TABULAR_PATH:Path = config["DL"]["tabular_path"]
RANDOM_STATE = config["DL"]["random_state"]
PANO_PATH:Path = config["DL"]["dl_path"]
TEST_SIZE = config["DL"]["test_size"]
VAL_SIZE = config["DL"]["val_size"]
FEATURES = config["features_keep"]
for val in ["geometry","dep","zone_id","pop_density"]:
    while val in FEATURES:
        FEATURES.remove(val)
#FEATURES = ['transport_density', 'poi_density', 'activity_diversity', 'total_building_volume_density', 'activity_ratio', 'nb_transports_density', 'nb_leisure_density', 'primary_road_ratio']
TARGET = "pop_density"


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

def hierarchical_clustering_features(x_train: pd.DataFrame, threshold: float = 1.5) -> Dict[int, List[str]]:
    """
    Regroupe les features par clustering hierarchique base sur leur correlation.
    threshold : distance de coupe du dendrogramme (plus bas = clusters plus stricts/petits,
                plus haut = clusters plus larges regroupant plus de variables ensemble).
    """
    # Retire les colonnes a variance nulle : une correlation n'a pas de sens pour elles
    zero_variance_cols = x_train.columns[x_train.std() == 0].tolist()
    if zero_variance_cols:
        print(f"Colonnes a variance nulle retirees du clustering : {zero_variance_cols}")
        x_train = x_train.drop(columns=zero_variance_cols)

    corr = x_train.corr(method="spearman").values
    distance_matrix = 1 - np.abs(corr)
    np.fill_diagonal(distance_matrix, 0)

    # Securite supplementaire : si des NaN subsistent malgre tout (cas limite), les neutraliser
    if np.isnan(distance_matrix).any():
        n_nan = np.isnan(distance_matrix).sum()
        print(f"ATTENTION : {n_nan} valeurs NaN dans la matrice de distance, remplacees par distance max (1.0)")
        distance_matrix = np.nan_to_num(distance_matrix, nan=1.0)

    condensed_distance = squareform(distance_matrix, checks=False)
    linkage = ward(condensed_distance)

    # Dendrogramme (visualisation)
    plt.figure(figsize=(12, 6))
    dendrogram(linkage, labels=x_train.columns.tolist(), leaf_rotation=90)
    plt.title("Clustering hierarchique des features (par correlation)")
    plt.ylabel("Distance (1 - |correlation|)")
    plt.tight_layout()
    path = Path("data/feature_importance/hierarchical_clustering_dendrogram.png")
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(path), dpi=150)
    plt.close()

    # Coupe du dendrogramme a une distance donnee -> assigne chaque feature a un cluster
    cluster_ids = fcluster(linkage, t=threshold, criterion="distance")
    clusters: Dict[int, List[str]] = {}
    for feature_name, cluster_id in zip(x_train.columns, cluster_ids):
        clusters.setdefault(int(cluster_id), []).append(feature_name)
    return clusters

def select_representative_features(clusters: Dict[int, List[str]],
                                perm_importance: pd.Series) -> List[str]:
    """Garde une seule feature par cluster : celle avec la plus forte permutation importance"""
    selected = []
    for cluster_id, members in clusters.items():
        if len(members) == 1:
            selected.append(members[0])
        else:
            best_feature = perm_importance[members].idxmax()
            print(f"Cluster {cluster_id} {members} -> feature retenue : {best_feature}")
            selected.append(best_feature)
    return selected

def train_model(x_train:pd.DataFrame,y_train:pd.Series,
                x_test:pd.DataFrame,y_test:pd.Series)->None:
    # NATIVE METHOD
    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(x_train, y_train)
    
    y_pred = model.predict(x_test)
    print("\n=== Model performance (test set) ===")
    print(f"R2  = {r2_score(y_test, y_pred):.3f}")
    print(f"MAE = {mean_absolute_error(y_test, y_pred):.3f}")
    
    native_importance = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False)
    
    print("\n=== Native feature importance(Random Forest) ===")
    print(native_importance.to_string())
    
    plt.figure(figsize=(8, 8))
    native_importance.plot(kind="barh")
    plt.gca().invert_yaxis()
    plt.title("Native feature importance (Random Forest)")
    plt.xlabel("Importance")
    plt.tight_layout()
    path = Path("data/feature_importance/native_feature_importance.png")
    path.parent.mkdir(parents=True,exist_ok=True)
    plt.savefig(str(path), dpi=150)
    plt.close()

    # PERMUTATION IMPORTANCE METHOD
    perm_result = permutation_importance(model, x_test, y_test, n_repeats=20,
                                         random_state=RANDOM_STATE, n_jobs=-1, scoring="r2")
    perm_importance = pd.Series(perm_result.importances_mean, index=FEATURES).sort_values(ascending=False)

    print("\n=== Feature importance par permutation (basee sur la baisse de R2) ===")
    print(perm_importance.to_string())
    
    plt.figure(figsize=(8, 8))
    perm_importance.plot(kind="barh", color="darkorange")
    plt.gca().invert_yaxis()
    plt.title("Feature importance from permutation")
    plt.xlabel("Reduction mean of R2 when a feature is mixed")
    plt.tight_layout()
    plt.savefig("data/feature_importance/feature_importance_permutation.png", dpi=150)
    plt.close()

    clusters = hierarchical_clustering_features(x_train, threshold=0.7)
    reduced_features = select_representative_features(clusters, perm_importance)
    print(f"\n=== Features retenues apres clustering ({len(reduced_features)}/{len(FEATURES)}) ===")
    print(reduced_features)

    # Re-entrainement avec uniquement les features retenues, pour verifier l'impact
    model_reduced = RandomForestRegressor(n_estimators=300, max_depth=None, random_state=RANDOM_STATE, n_jobs=-1)
    model_reduced.fit(x_train[reduced_features], y_train)
    y_pred_reduced = model_reduced.predict(x_test[reduced_features])
    print("\n=== Performance avec features reduites ===")
    print(f"R2  = {r2_score(y_test, y_pred_reduced):.3f}")
    print(f"MAE = {mean_absolute_error(y_test, y_pred_reduced):.3f}")
    

if __name__=="__main__":
    df_train, df_val, df_test = load_split_data()
    x_train = pd.concat([df_train[FEATURES], df_val[FEATURES]]).reset_index(drop=True)
    y_train = pd.concat([df_train[TARGET], df_val[TARGET]]).reset_index(drop=True)
    x_test = df_test[FEATURES].copy()
    y_test = df_test[TARGET].copy()
    # Retire les features a variance nulle sur le train, une seule fois, coherent partout ensuite
    zero_variance_cols = x_train.columns[x_train.std() == 0].tolist()
    if zero_variance_cols:
        print(f"Features retirees (variance nulle sur le train) : {zero_variance_cols}")
        x_train = x_train.drop(columns=zero_variance_cols)
        x_test = x_test.drop(columns=zero_variance_cols)
        FEATURES = [f for f in FEATURES if f not in zero_variance_cols]  # garde FEATURES coherent

    #x_train = x_train#.drop(columns=["zone_id","dep", "pop_density"])
    #x_final = x_final#.drop(columns=["zone_id","dep", "pop_density"])
    #train_model(x_train, y_train,x_final,y_final)
    #x_train = x_train[['transport_density', 'poi_density', 'activity_diversity', 'total_building_volume_density', 'activity_ratio', 'nb_transports_density', 'nb_leisure_density', 'primary_road_ratio']]
    #x_test = x_test[['transport_density', 'poi_density', 'activity_diversity', 'total_building_volume_density', 'activity_ratio', 'nb_transports_density', 'nb_leisure_density', 'primary_road_ratio']]
    train_model(x_train, y_train, x_test, y_test)

    # seuil 0.3 : ['transport_density', 'poi_density', 'activity_diversity', 'total_building_volume_density', 'activity_ratio', 'nb_transports_density', 'nb_leisure_density', 'primary_road_ratio'] 
    # seuil 0.5 :['poi_density', 'activity_diversity', 'total_building_volume_density', 'activity_ratio', 'nb_transports_density', 'nb_leisure_density', 'primary_road_ratio']
    # seuil 0.7 :['poi_density', 'activity_diversity', 'total_building_volume_density', 'activity_ratio', 'nb_transports_density', 'nb_leisure_density', 'primary_road_ratio']

 
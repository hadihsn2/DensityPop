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
    perm_result = permutation_importance(model, x_test, y_test,
                                         n_repeats=20,
                                         random_state=RANDOM_STATE,
                                         n_jobs=-1,
                                         scoring="r2")
    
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

if __name__=="__main__":
    df_train, df_val, df_test = load_split_data()
    x_train = df_train[FEATURES].copy()
    y_train = df_train[TARGET].copy()
    x_test = df_test[FEATURES].copy()
    y_test = df_test[TARGET].copy()
    x_val = df_val[FEATURES].copy()
    y_val = df_val[TARGET].copy()

    x_first = pd.concat([x_val,x_train])
    y_first = pd.concat([y_val,y_train])

    x_final = pd.concat([x_val,x_test])
    y_final = pd.concat([y_val,y_test])

    x_train = x_train#.drop(columns=["zone_id","dep", "pop_density"])
    x_final = x_final#.drop(columns=["zone_id","dep", "pop_density"])
    #train_model(x_train, y_train,x_final,y_final)
    train_model(x_first, y_first,x_test,y_test)

 
"""
data_loader.py

- Opens all data sources
- Merges all datasets onto IRIS boundaries via code_iris
- Splits into train and test sets
"""
from sklearn.model_selection import train_test_split, GroupShuffleSplit
import os
from typing import List,Dict
import pandas as pd
from pathlib import Path
import yaml
with open("config/svi_config.yaml", "r") as file:
    config = yaml.safe_load(file) 

INPUT_PATH:Path = config["DL"]["tabular_path"]
RANDOM_STATE = config["DL"]["random_state"]
PANO_PATH:Path = config["DL"]["dl_path"]
TEST_SIZE = config["DL"]["test_size"]
VAL_SIZE = config["DL"]["val_size"]
CRS = config["projection"]["crs"]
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
    #df.to_csv("data/cleaned/list_iris_with_images.csv",index=False)
    return zones_of_interest

def load_split_data()-> tuple[pd.DataFrame,pd.DataFrame,pd.DataFrame]:
    """Loads either the train data or the test data"""
    group_col = dep


    df:pd.DataFrame = pd.read_parquet(INPUT_PATH)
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
    print("Length train set :", len(val_df))
    print("Length test set :", len(test_df))
    
    """
    print("TRAIN")
    print(train_df["pop_density"].describe())

    print("TEST")
    print(test_df["pop_density"].describe())
    """
    return train_df.reset_index(drop=True),val_df.reset_index(drop=True), test_df.reset_index(drop=True)



def load_data_with_split(path: Path) -> pd.DataFrame:
    """Load dataset with precomputed splits"""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")
    print("Loading data ...")
    return pd.read_parquet(path)
    

def get_split(df: pd.DataFrame, mode: str) -> tuple[pd.DataFrame,
                                                        pd.DataFrame,
                                                        pd.Series,
                                                        pd.Series,
                                                        pd.Series,
                                                        pd.Series,
                                                        pd.Series|None]:
    """Return train/test based on selected split mode"""

    
    if mode not in GROUP_MAP:
        raise ValueError(f"Unknown mode {mode}")

    group_col = GROUP_MAP[mode]

    if group_col not in df.columns:
        raise KeyError(f"{group_col} not found in dataset")

    available = [col for col in FEATURES if col in df.columns]

    X: pd.DataFrame = df[available].copy()
    y: pd.Series = df["pop_density"].copy()
    ids: pd.Series = df["code_iris"].copy()

    # encode hour
    if "hour" in X.columns and X["hour"].dtype == object:
        X["hour"] = X["hour"].str.extract(r"(\d+)").astype(float)

    if mode == "random":
        from sklearn.model_selection import train_test_split

        X_train, X_test, y_train, y_test, id_train, id_test = train_test_split(
            X, y, ids,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            shuffle=True
        )
        groups = None

    else:
        split_col = f"split_{mode}"   # "split_region" or "split_dep"

        if split_col not in df.columns:
            raise KeyError(f"{split_col} not found in dataset")

        train_mask = df[split_col] == "train"
        test_mask  = df[split_col] == "test"

        X_train, X_test = X[train_mask], X[test_mask]
        y_train, y_test = y[train_mask], y[test_mask]
        id_train, id_test = ids[train_mask], ids[test_mask]

        groups = df.loc[train_mask, group_col]

    return X_train, X_test, y_train, y_test, id_train, id_test, groups


if __name__ == "__main__":
    
    #merged = load_data_with_split(INPUT_PATH)
    #X_train, X_test, y_train, y_test, ids_train, ids_test, groups = get_split(merged,mode="region")
    print("Data ready for modelling")
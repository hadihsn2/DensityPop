"""
random_forest.py

Random Forest regression for population density prediction
"""
import os
from typing import List,Dict
import pandas as pd
from scipy.stats import randint, uniform
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import RandomizedSearchCV
from sklearn.model_selection import GroupKFold
"""
import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
"""
from data_loader import FEATURES,TARGET,INPUT_PATH
import yaml
with open("config/svi_config.yaml", "r") as file:
    config = yaml.safe_load(file) 

RANDOM_STATE = config["DL"]["random_state"]
PANO_PATH:Path = config["DL"]["dl_path"]
TEST_SIZE = config["DL"]["test_size"]
VAL_SIZE = config["DL"]["val_size"]
CRS = config["projection"]["crs"]

PARAMS_CV = {
    "n_estimators":     randint(200, 600),
    "max_depth":        randint(5, 20),
    "min_samples_split": randint(3, 15),
    "min_samples_leaf":  randint(5, 20),
    "max_features": ["sqrt", "log2", 0.5, 0.7],
    "max_samples": uniform(0.6, 0.35),
}

OUTPUT_PATH = Path("data/predictions/random_forest")
MODE:str="dep" # random, region, dep

"""
def load_splits(mode: str):
    df = load_data_with_split(INPUT_PATH)
    return get_split(df, mode)
"""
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


def evaluate(model, X: pd.DataFrame, y: pd.Series, split_name: str) -> None : 
    """Print regression metrics for a given split"""
    y_pred = model.predict(X)

    print(f"----{split_name}----")
    print(f"MAE : {mean_absolute_error(y, y_pred):.4f}")
    #print(f"RMSE : {root_mean_squared_error(y, y_pred):.4f}")
    print(f"R2 : {r2_score(y, y_pred):.4f}")


def train_best_model(x_train : pd.DataFrame, 
                    x_test : pd.DataFrame,
                    y_train : pd.Series,
                    y_test : pd.Series,
                    groups:pd.Series|None,
                    params_dict : dict) -> RandomizedSearchCV : 
    """Train RF, search best hyperparameters, evaluate on test set."""

    rf = RandomForestRegressor(random_state = RANDOM_STATE, n_jobs = -1)

    cv = GroupKFold(n_splits=5)

    rand_search = RandomizedSearchCV(
        estimator=rf,
        param_distributions=params_dict,
        n_iter=30,
        cv=cv,
        scoring="r2",
        n_jobs=-1,
        random_state=RANDOM_STATE,
        verbose=1,
    )
    
    if groups is not None:
        rand_search.fit(x_train, y_train, groups=groups)
    else:
        rand_search.fit(x_train, y_train)
    """
    rand_search.fit(x_train, y_train)
    """
    print("Best hyperparameters:", rand_search.best_params_)
    evaluate(rand_search.best_estimator_, x_train, y_train, "Train")
    evaluate(rand_search.best_estimator_, x_test, y_test, "Test")

    return rand_search
 

def export_predictions(
        x_test: pd.DataFrame,
        y_test: pd.Series,
        model,
        #id_test: pd.Series,
        output_path: Path,
        mode:str):

    output_path.mkdir(parents=True, exist_ok=True)

    y_pred = model.predict(x_test)

    df_out = pd.DataFrame({
        #"zone_id": id_test.values,
        "predicted_density": y_pred,
        "real_density": y_test.values
    })
    dest = output_path / f"rf_predictions{mode}.csv"
    df_out.to_csv(dest, index=False)

    print(f"RF predictions exported to {dest.parent.name}")

if __name__=="__main__":
    df_train, df_val, df_test = load_split_data()

    x_train = df_train[FEATURES].copy()
    y_train = df_train[TARGET].copy()
    x_val   = df_val[FEATURES].copy()
    y_val   = df_val[TARGET].copy()
    x_test  = df_test[FEATURES].copy()
    y_test  = df_test[TARGET].copy()

    groups = df_train["department"]  # GroupKFold

    search_result = train_best_model(
        x_train,
        x_test,
        y_train,
        y_test,
        groups,
        PARAMS_CV
    )

    best_model = search_result.best_estimator_
    evaluate(best_model, x_val, y_val, "Validation")
    export_predictions(x_test, y_test, best_model, OUTPUT_PATH, MODE)
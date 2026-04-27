"""
random_forest.py

Random Forest regression for population density prediction
"""
import geopandas as gpd
import pandas as pd
from scipy.stats import randint, uniform
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import RandomizedSearchCV

import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
from step_3_modelisation.data_loader import (
    load_data, merge_data_with_iris, train_val_test_split, INPUTS_PATHS
)
RANDOM_STATE = 42

PARAMS_CV = {
    "n_estimators":     randint(200, 600),
    "max_depth":        randint(5, 20),
    "min_samples_split": randint(3, 15),
    "min_samples_leaf":  randint(5, 20),
    "max_features": ["sqrt", "log2", 0.5, 0.7],
    "max_samples": uniform(0.6, 0.35),
}

OUTPUT_PATH = Path("data/predictions/random_forest/")

def load_splits() -> tuple[
        gpd.GeoDataFrame, 
        gpd.GeoDataFrame,
        pd.Series, 
        pd.Series]:
    """Returns x_train, x_test, y_train, y_test"""

    iris_path = next(p  for p in INPUTS_PATHS if "iris" in p.parts)
    if iris_path is None : 
        raise FileNotFoundError("No IRIS file found in INPUTS_PATHS")
    iris = load_data(iris_path)

    other_paths = [col for col in INPUTS_PATHS if col != iris_path]
    data_list = [load_data(p) for p in other_paths]

    names = [p.parent.name for p in other_paths]
    merged = merge_data_with_iris(data_list, iris, names)

    return train_val_test_split(merged)

def evaluate(model, X: gpd.GeoDataFrame, y: pd.Series, split_name: str) -> None : 
    """Print regression metrics for a given split"""
    y_pred = model.predict(X)

    print(f"----{split_name}----")
    print(f"MAE : {mean_absolute_error(y, y_pred):.4f}")
    print(f"RMSE : {root_mean_squared_error(y, y_pred):.4f}")
    print(f"R2 : {r2_score(y, y_pred):.4f}")


def train_best_model(x_train : gpd.GeoDataFrame, 
                    x_test : gpd.GeoDataFrame,
                    y_train : pd.Series,
                    y_test : pd.Series,
                    params_dict : dict) -> RandomizedSearchCV : 
    """Train RF, search best hyperparameters, evaluate on test set."""

    x_train = x_train.drop(columns=["geometry"]).copy()
    x_test = x_test.drop(columns=["geometry"]).copy()

    #feature_to_exclude = "code_iris"

    rf = RandomForestRegressor(random_state = RANDOM_STATE, n_jobs = -1)
    
    rand_search = RandomizedSearchCV(
        estimator=rf,
        param_distributions=params_dict,
        n_iter=10,
        cv=5,
        scoring="r2",
        n_jobs=-1,
        random_state=RANDOM_STATE,
        verbose=1,
    )
    rand_search.fit(x_train, y_train)

    print("Best hyperparameters:", rand_search.best_params_)
    evaluate(rand_search.best_estimator_, x_train, y_train, "Train")
    evaluate(rand_search.best_estimator_, x_test, y_test, "Test")



    return rand_search
 

def export_predictions(
        x_test : gpd.GeoDataFrame,
        y_test : pd.Series,
        model : RandomizedSearchCV,
        output_path : Path) -> None :
    """Exports Random Forest prediction to CSV"""
    output_path.mkdir(parents=True, exist_ok=True)

    x_test = x_test.drop(columns=["geometry"]).copy()

    feature_to_exclude = "code_iris"
    code_iris_to_merge = x_test["code_iris"]

    y_pred = model.predict(x_test)
    df_out = x_test.copy()
    df_out["predicted_density"] = y_pred
    df_out["real_density"] = y_test

    dest = output_path / "rf_predictions.csv"

    df_out.to_csv(dest, index=False)

    print(f"RF predictions exported to {output_path}")

if __name__=="__main__":
    X_train, X_test, y_train, y_test = load_splits()
    best_model = train_best_model(X_train, 
                             X_test, 
                             y_train, 
                             y_test, 
                             PARAMS_CV)
    export_predictions(X_test, y_test, best_model, OUTPUT_PATH)


"""
random_forest.py

Random Forest regression for population density prediction
"""

import pandas as pd
from scipy.stats import randint, uniform
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import RandomizedSearchCV
from sklearn.model_selection import GroupKFold
"""
import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
"""
from step_3_modelisation.geostrat_split.data_loader import (
    load_data_with_split, get_split, INPUT_PATH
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

OUTPUT_PATH = Path("data/predictions/random_forest")
MODE:str="region" # random, region, dep

def load_splits(mode="region"):
    df = load_data_with_split(INPUT_PATH)
    return get_split(df, mode)


def evaluate(model, X: pd.DataFrame, y: pd.Series, split_name: str) -> None : 
    """Print regression metrics for a given split"""
    y_pred = model.predict(X)

    print(f"----{split_name}----")
    print(f"MAE : {mean_absolute_error(y, y_pred):.4f}")
    print(f"RMSE : {root_mean_squared_error(y, y_pred):.4f}")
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

    print("Best hyperparameters:", rand_search.best_params_)
    evaluate(rand_search.best_estimator_, x_train, y_train, "Train")
    evaluate(rand_search.best_estimator_, x_test, y_test, "Test")

    return rand_search
 

def export_predictions(
        x_test: pd.DataFrame,
        y_test: pd.Series,
        model,
        id_test: pd.Series,
        output_path: Path,
        mode:str):

    output_path.mkdir(parents=True, exist_ok=True)

    y_pred = model.predict(x_test)

    df_out = pd.DataFrame({
        "code_iris": id_test.values,
        "predicted_density": y_pred,
        "real_density": y_test.values
    })
    dest = output_path / f"rf_predictions{mode}.csv"
    df_out.to_csv(dest, index=False)

    print(f"RF predictions exported to {dest.parent.name}")

if __name__=="__main__":
    
    X_train, X_test, y_train, y_test, ids_train, ids_test, groups = load_splits(mode=MODE)

    best_model = train_best_model(
        X_train, 
        X_test, 
        y_train, 
        y_test,
        groups, 
        PARAMS_CV
    )

    export_predictions(X_test, y_test, best_model, ids_test, OUTPUT_PATH, MODE)


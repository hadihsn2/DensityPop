"""
interactive_map.py

Creates interactive maps to visualize results
"""

import pandas as pd
import geopandas as gpd
import folium
from pathlib import Path

PARAMS = {
"POSITION" : [47, 1],
"ZOOM" : 6,
"TILES" : "cartodbpositron",
}

IRIS_PATH = Path("data/cleaned/iris/iris_cleaned.gpkg")

PRED_PATHS = {
 "rf_predictions" : Path("data/predictions/random_forest/rf_predictions.csv"),
 "xgboost_predictions" : Path("data/predictions/xgboost/xgb_predictions.csv")
}

OUTPUT_PATH = Path("data/predictions")



def load_gdf(iris_path : Path, pred_path : Path) -> gpd.GeoDataFrame : 
    """Loads CSV predictions and join to iris boundaries"""
    
    if not iris_path.exists():
        raise FileNotFoundError(f"IRIS path doesn't exit at {iris_path}")
    iris = (gpd.read_file(iris_path)
            .to_crs(4326)[["geometry", "code_iris"]]
            .copy()
            )
    
    iris["code_iris"] = iris["code_iris"].astype(str)

    if not pred_path.exists():
        raise FileNotFoundError(f"{pred_path.parent.name} path doesn't exit at {pred_path}")
    predictions = pd.read_csv(pred_path)

    predictions["code_iris"] = predictions["code_iris"].astype(str)
    predictions["residue"] = predictions["real_density"]-predictions["predicted_density"]

    pred_in_iris = iris.merge(predictions, on="code_iris", how="left")

    return pred_in_iris


def map_creation(gdf : gpd.GeoDataFrame, 
                 pred_path: Path, 
                 output_path : Path,
                 model_name : str) -> None:
    """Creates a folium map"""

    fmap = folium.Map(location = PARAMS["POSITION"],
                   zoom_start = PARAMS["ZOOM"],
                   tiles = PARAMS["TILES"])
    
    choropleth = folium.Choropleth(
        geo_data=gdf.to_json(),
        data=gdf,
        columns=["code_iris", "predicted_density", "real_density", "residue"],   # [key, value]
        key_on="feature.properties.code_iris",   
        fill_color="YlOrRd",
        fill_opacity=0.7,
        line_opacity=0.2,
        legend_name="Predicted population density",
        name=model_name,
    )

    choropleth.add_to(fmap)

    folium.GeoJsonTooltip(
        fields=["code_iris", "predicted_density", "real_density", "residue"],
        aliases=["IRIS :", "Predicted population :", "Real population density", "Residues (real-pred)"],
    ).add_to(choropleth.geojson)

    folium.LayerControl().add_to(fmap)

    dest = output_path / pred_path.parent.name / f"{str(pred_path.parent.name)}_map.html"
    dest.parent.mkdir(parents=True, exist_ok=True)
    fmap.save(dest)


if __name__=="__main__":

    for model_name, pred_path in PRED_PATHS.items():
        gdf = load_gdf(IRIS_PATH, pred_path)
        map = map_creation(gdf, pred_path, OUTPUT_PATH, pred_path.parent.name)    

    


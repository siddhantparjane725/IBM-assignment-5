"""One-off deployment of the locally trained best model to Watson Machine Learning.

    python -m src.train                 # creates models/best_model.joblib
    python -m watson.deploy_to_watson   # uploads + creates an online deployment (scoring endpoint)
"""
import os

import joblib

from src import config as C
from src.preprocess import load_data, split_xy
from . import wml_utils as W


def main():
    client = W.get_client()
    pipeline = joblib.load(C.MODEL_PATH)
    X, y = split_xy(load_data())
    name = os.environ.get("WML_DEPLOYMENT_NAME", "attrition-model-online")
    model_id = W.store_model(client, pipeline, X, y, name=f"{name}-model",
                             description="Employee attrition classifier (sklearn Pipeline)")
    dep_id = W.create_or_update_deployment(client, model_id, name)
    print("model_id     :", model_id)
    print("deployment_id:", dep_id)
    print("scoring URL  :", client.deployments.get_scoring_href(client.deployments.get_details(dep_id)))


if __name__ == "__main__":
    main()

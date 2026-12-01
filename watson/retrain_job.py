"""Automated retraining + redeployment - schedule THIS file as a Watson Studio Job.

Steps: load latest data -> retrain/compare all models -> quality gate -> store new model version ->
point the existing online deployment at it.

Quality gate: the new best model is only deployed if its hold-out ROC-AUC >= MIN_AUC (default 0.70),
so a bad retrain can never replace a good production model.
"""
import os
import sys

import joblib

from src import config as C
from src.preprocess import load_data, split_xy
from src.train import run_training


def main() -> int:
    metrics = run_training(verbose=True)
    auc = metrics["test_metrics"]["roc_auc"]
    min_auc = float(os.environ.get("MIN_AUC", "0.70"))
    print(f"New best model: {metrics['best_model']}  hold-out AUC={auc:.3f}  (gate >= {min_auc})")
    if auc < min_auc:
        print("Quality gate FAILED - keeping the current deployment.")
        return 1
    from . import wml_utils as W      # imported here so training still works without IBM libs
    client = W.get_client()
    X, y = split_xy(load_data())
    name = os.environ.get("WML_DEPLOYMENT_NAME", "attrition-model-online")
    model_id = W.store_model(client, joblib.load(C.MODEL_PATH), X, y, name=f"{name}-model",
                             description=f"Auto-retrained {metrics['trained_at_utc']} AUC={auc:.3f}")
    dep_id = W.create_or_update_deployment(client, model_id, name)
    print("Deployed model", model_id, "to deployment", dep_id)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Train and compare classical ML, Neural Network, Bayesian and Discriminant Analysis models.

Run:  python -m src.train
Outputs (models/, reports/figures/, data/):
  best_model.joblib, metrics.json, model_comparison.csv, feature_importance.csv,
  scored_employees.csv (out-of-fold risk scores), ROC / confusion-matrix figures.
"""
import json
import time
import warnings
from datetime import datetime, timezone

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from . import config as C
from .preprocess import build_preprocessor, load_data, split_xy

warnings.filterwarnings("ignore")

# name -> (estimator, hyper-parameter grid, family)
MODELS = {
    "Logistic Regression": (LogisticRegression(max_iter=2000, class_weight="balanced"),
                            {"clf__C": [0.01, 0.1, 1, 10]}, "Classical ML"),
    "Random Forest": (RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                             random_state=C.RANDOM_STATE, n_jobs=-1),
                      {"clf__max_depth": [4, 8, None], "clf__min_samples_leaf": [1, 5]}, "Classical ML"),
    "Gradient Boosting": (GradientBoostingClassifier(random_state=C.RANDOM_STATE),
                          {"clf__n_estimators": [100, 200], "clf__max_depth": [2, 3],
                           "clf__learning_rate": [0.05, 0.1]}, "Classical ML"),
    "Neural Network (MLP)": (MLPClassifier(early_stopping=True, max_iter=800, random_state=C.RANDOM_STATE),
                             {"clf__hidden_layer_sizes": [(32,), (64, 32)], "clf__alpha": [1e-3, 1e-1, 1.0]},
                             "Neural Network"),
    "Gaussian Naive Bayes": (GaussianNB(), {"clf__var_smoothing": [1e-9, 1e-6, 1e-3, 1e-1]}, "Bayesian"),
    "LDA": (LinearDiscriminantAnalysis(solver="lsqr"), {"clf__shrinkage": [None, "auto"]},
            "Discriminant Analysis"),
    "QDA": (QuadraticDiscriminantAnalysis(), {"clf__reg_param": [0.3, 0.6, 0.9]}, "Discriminant Analysis"),
}


def make_pipe(est):
    return Pipeline([("prep", build_preprocessor()), ("clf", est)])


def evaluate(pipe, X_te, y_te):
    proba = pipe.predict_proba(X_te)[:, 1]
    pred = (proba >= 0.5).astype(int)
    # latency benchmark: single-record scoring, as an online endpoint would do
    row = X_te.iloc[[0]]
    times = []
    for _ in range(100):
        t = time.perf_counter()
        pipe.predict_proba(row)
        times.append((time.perf_counter() - t) * 1000)
    return proba, {
        "accuracy": accuracy_score(y_te, pred), "precision": precision_score(y_te, pred, zero_division=0),
        "recall": recall_score(y_te, pred), "f1": f1_score(y_te, pred),
        "roc_auc": roc_auc_score(y_te, proba),
        "latency_ms_mean": float(np.mean(times)), "latency_ms_p95": float(np.percentile(times, 95)),
    }


def run_training(verbose: bool = True) -> dict:
    C.MODEL_DIR.mkdir(exist_ok=True)
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()
    X, y = split_xy(df)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=C.TEST_SIZE, stratify=y,
                                              random_state=C.RANDOM_STATE)
    cv = StratifiedKFold(5, shuffle=True, random_state=C.RANDOM_STATE)

    rows, fitted, probas = [], {}, {}
    for name, (est, grid, family) in MODELS.items():
        gs = GridSearchCV(make_pipe(est), grid, scoring="roc_auc", cv=cv, n_jobs=-1)
        gs.fit(X_tr, y_tr)
        proba, m = evaluate(gs.best_estimator_, X_te, y_te)
        fitted[name], probas[name] = gs.best_estimator_, proba
        rows.append({"model": name, "family": family, "cv_roc_auc": gs.best_score_,
                     "best_params": str({k.replace("clf__", ""): v for k, v in gs.best_params_.items()}), **m})
        if verbose:
            print(f"{name:22s} CV-AUC={gs.best_score_:.3f}  test-AUC={m['roc_auc']:.3f}  F1={m['f1']:.3f}")

    comp = pd.DataFrame(rows).sort_values("cv_roc_auc", ascending=False).reset_index(drop=True)
    comp.to_csv(C.COMPARISON_PATH, index=False)
    best_name = comp.loc[0, "model"]          # chosen on CV score only (no test-set peeking)
    best = fitted[best_name]
    if verbose:
        print(f"\nBest model (by 5-fold CV ROC-AUC): {best_name}")

    # refit the winner on ALL data for deployment; keep test metrics from the hold-out run
    deploy_model = make_pipe(MODELS[best_name][0]).set_params(
        **{k: v for k, v in best.get_params().items() if k.startswith("clf__")}).fit(X, y)
    joblib.dump(deploy_model, C.MODEL_PATH)

    # out-of-fold risk scores for every employee (honest, not in-sample)
    oof = cross_val_predict(make_pipe(best.named_steps["clf"]), X, y, cv=cv, method="predict_proba")[:, 1]
    scored = df.copy()
    scored["attrition_probability"] = oof
    scored["risk_category"] = pd.cut(oof, C.RISK_BINS, labels=C.RISK_LABELS, right=False)
    scored.to_csv(C.SCORED_PATH, index=False)

    # explainability: permutation importance on raw features of the held-out set
    pi = permutation_importance(best, X_te, y_te, scoring="roc_auc", n_repeats=10,
                                random_state=C.RANDOM_STATE, n_jobs=-1)
    imp = pd.DataFrame({"feature": X.columns, "importance": pi.importances_mean,
                        "std": pi.importances_std}).sort_values("importance", ascending=False)
    imp.to_csv(C.IMPORTANCE_PATH, index=False)

    # figures
    plt.figure(figsize=(7, 5))
    for n, p in probas.items():
        fpr, tpr, _ = roc_curve(y_te, p)
        plt.plot(fpr, tpr, label=f"{n} ({roc_auc_score(y_te, p):.2f})")
    plt.plot([0, 1], [0, 1], "k--", lw=0.8)
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title("ROC curves - hold-out test set"); plt.legend(fontsize=7); plt.tight_layout()
    plt.savefig(C.FIG_DIR / "roc_curves.png", dpi=150); plt.close()

    cm = confusion_matrix(y_te, (probas[best_name] >= 0.5).astype(int))
    ConfusionMatrixDisplay(cm, display_labels=["Stay", "Leave"]).plot(cmap="Blues", colorbar=False)
    plt.title(f"Confusion matrix - {best_name}"); plt.tight_layout()
    plt.savefig(C.FIG_DIR / "confusion_matrix.png", dpi=150); plt.close()

    top = imp.head(10).iloc[::-1]
    plt.figure(figsize=(7, 4.5)); plt.barh(top.feature, top.importance, color="#1f4e79")
    plt.xlabel("Drop in ROC-AUC when shuffled"); plt.title("Top drivers of attrition")
    plt.tight_layout(); plt.savefig(C.FIG_DIR / "feature_importance.png", dpi=150); plt.close()

    plt.figure(figsize=(7, 4)); s = comp.sort_values("roc_auc")
    plt.barh(s.model, s.roc_auc, color="#2e75b6"); plt.xlabel("Test ROC-AUC")
    plt.title("Model comparison"); plt.tight_layout()
    plt.savefig(C.FIG_DIR / "model_comparison.png", dpi=150); plt.close()

    best_row = comp.iloc[0].to_dict()
    metrics = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "data_source": "real IBM HR dataset" if C.REAL_DATA_PATH.exists() else "synthetic (same schema)",
        "n_rows": int(len(df)), "attrition_rate": float(y.mean()),
        "best_model": best_name, "best_model_family": best_row["family"],
        "best_params": best_row["best_params"],
        "test_metrics": {k: float(best_row[k]) for k in
                         ["accuracy", "precision", "recall", "f1", "roc_auc", "latency_ms_mean", "latency_ms_p95"]},
        "cv_roc_auc": float(best_row["cv_roc_auc"]),
        "confusion_matrix": cm.tolist(),
        "risk_thresholds": {"low_below": C.RISK_BINS[1], "high_from": C.RISK_BINS[2]},
        "features": C.FEATURES,
    }
    C.METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    run_training()

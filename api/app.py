"""Local REST API for attrition scoring (mirrors the Watson ML online-scoring contract).

Run:   python -m api.app          (http://127.0.0.1:5000)
Auth:  set API_KEY in the environment -> clients must send header  X-API-Key: <key>
"""
import hmac
import json
import os
from functools import lru_cache

import joblib
import pandas as pd
from flask import Flask, jsonify, request

from src import config as C
from src.kpis import risk_for_probability

app = Flask(__name__)


@lru_cache(maxsize=1)
def get_model():
    return joblib.load(C.MODEL_PATH)


@lru_cache(maxsize=1)
def get_meta():
    return json.loads(C.METRICS_PATH.read_text()) if C.METRICS_PATH.exists() else {}


@app.before_request
def check_key():
    key = os.environ.get("API_KEY")
    if key and request.path != "/health":
        if not hmac.compare_digest(request.headers.get("X-API-Key", ""), key):
            return jsonify(error="Unauthorized: missing or invalid X-API-Key"), 401


class BadRequest(Exception):
    pass


def to_frame(records):
    if not isinstance(records, list) or not records:
        raise BadRequest("Expected a non-empty list of employee records")
    df = pd.DataFrame(records)
    missing = [c for c in C.FEATURES if c not in df.columns]
    if missing:
        raise BadRequest(f"Missing required fields: {missing}")
    df = df[C.FEATURES].copy()
    for col in C.NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    bad = [c for c in C.NUMERIC if df[c].isna().any()]
    if bad:
        raise BadRequest(f"Non-numeric or empty values in: {bad}")
    return df


def score(df):
    proba = get_model().predict_proba(df)[:, 1]
    return [{"attrition_probability": round(float(p), 4),
             "prediction": "Yes" if p >= 0.5 else "No",
             "risk_category": risk_for_probability(float(p))} for p in proba]


@app.get("/health")
def health():
    return jsonify(status="ok", model_loaded=C.MODEL_PATH.exists())


@app.get("/model-info")
def model_info():
    m = get_meta()
    return jsonify(best_model=m.get("best_model"), trained_at_utc=m.get("trained_at_utc"),
                   test_metrics=m.get("test_metrics"), required_fields=C.FEATURES)


@app.post("/predict")
def predict():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify(error="Body must be a JSON object of employee fields"), 400
    try:
        result = score(to_frame([body]))[0]
    except BadRequest as e:
        return jsonify(error=str(e)), 400
    return jsonify(result)


@app.post("/predict/batch")
def predict_batch():
    body = request.get_json(silent=True)
    try:
        records = body.get("employees") if isinstance(body, dict) else None
        results = score(to_frame(records))
    except BadRequest as e:
        return jsonify(error=str(e)), 400
    return jsonify(count=len(results), predictions=results)


@app.post("/score")
def score_wml_format():
    """Same payload shape as IBM WML online scoring: {"input_data":[{"fields":[...],"values":[[...]]}]}"""
    body = request.get_json(silent=True) or {}
    try:
        block = body["input_data"][0]
        df = to_frame([dict(zip(block["fields"], row)) for row in block["values"]])
    except (KeyError, IndexError, TypeError):
        return jsonify(error='Expected {"input_data":[{"fields":[...],"values":[[...]]}]}'), 400
    except BadRequest as e:
        return jsonify(error=str(e)), 400
    proba = get_model().predict_proba(df)
    return jsonify(predictions=[{"fields": ["prediction", "probability"],
                                 "values": [[int(p[1] >= 0.5), p.tolist()] for p in proba]}])


@app.errorhandler(404)
def not_found(_):
    return jsonify(error="Not found"), 404


@app.errorhandler(500)
def server_error(_):
    return jsonify(error="Internal server error"), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)

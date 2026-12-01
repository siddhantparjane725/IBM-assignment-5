"""Call the deployed Watson ML scoring endpoint over REST (IAM token + POST).

    python -m watson.score_watson            # scores one sample employee
Environment: WML_API_KEY, WML_URL (region), WML_SPACE_ID, WML_DEPLOYMENT_ID  (or WML_SCORING_URL)
"""
import json
import os

import requests

from src import config as C
from src.data_gen import generate
from src.preprocess import split_xy

IAM_URL = "https://iam.cloud.ibm.com/identity/token"


def iam_token(api_key: str) -> str:
    r = requests.post(IAM_URL, data={"apikey": api_key, "grant_type": "urn:ibm:params:oauth:grant-type:apikey"},
                      headers={"Content-Type": "application/x-www-form-urlencoded"}, timeout=30)
    r.raise_for_status()
    return r.json()["access_token"]


def scoring_url() -> str:
    if os.environ.get("WML_SCORING_URL"):
        return os.environ["WML_SCORING_URL"]
    return (f"{os.environ['WML_URL']}/ml/v4/deployments/{os.environ['WML_DEPLOYMENT_ID']}"
            "/predictions?version=2021-05-01")


def score(records: list[dict]) -> dict:
    payload = {"input_data": [{"fields": C.FEATURES, "values": [[r[f] for f in C.FEATURES] for r in records]}]}
    headers = {"Authorization": f"Bearer {iam_token(os.environ['WML_API_KEY'])}", "Content-Type": "application/json"}
    r = requests.post(scoring_url(), json=payload, headers=headers, timeout=30)
    if r.status_code != 200:                       # 400 bad payload, 401 bad token, 500 server error
        raise RuntimeError(f"Scoring failed ({r.status_code}): {r.text}")
    return r.json()


if __name__ == "__main__":
    X, _ = split_xy(generate(5, seed=7))
    rec = {k: (v.item() if hasattr(v, "item") else v) for k, v in X.iloc[0].to_dict().items()}
    print(json.dumps(score([rec]), indent=2))

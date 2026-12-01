# IBM Watson Studio & Watson Machine Learning - Deployment Guide

> IBM has been renaming these products (Watson Studio / Watson Machine Learning -> watsonx.ai Studio / Runtime).
> Menu names may differ slightly in your account; the concepts and API calls are the same.
> These steps could not be executed when this repo was generated - run them in your own IBM Cloud account.

## 1. One-time setup
1. Create / log in to an **IBM Cloud** account (a Lite/free plan is enough for this assignment).
2. Provision **Watson Studio** and **Watson Machine Learning** services (same region, e.g. Dallas `us-south`).
3. In Watson Studio create a **Project** (e.g. `attrition-analytics`).
4. Create a **Deployment Space** (e.g. `attrition-dev`) and associate your WML instance. Copy its **Space ID**
   (Space -> Manage -> General).
5. IBM Cloud -> Manage -> Access (IAM) -> **API keys** -> create a key. Copy it.
6. `cp .env.example .env` and fill `WML_URL` (e.g. `https://us-south.ml.cloud.ibm.com`), `WML_API_KEY`, `WML_SPACE_ID`.
   Load them (`export $(grep -v '^#' .env | xargs)` on macOS/Linux, or set them in PowerShell).

## 2. Deploy the model (online scoring endpoint)
```bash
python -m src.train
python -m watson.deploy_to_watson
```
**Version matching matters:** Watson runtimes support specific scikit-learn versions. List them with
`client.software_specifications.list()` and set `WML_SOFTWARE_SPEC` / `WML_MODEL_TYPE` in `.env`. If the deployment
fails to load the model, train locally with the same scikit-learn version as the runtime (e.g. `pip install scikit-learn==1.3.2`).

## 3. Test the endpoint
Copy the deployment ID printed by the script into `.env` as `WML_DEPLOYMENT_ID`, then `python -m watson.score_watson`.
You can also test in the UI: Deployment space -> Deployments -> your deployment -> **Test** tab.

## 4. Automated retraining with Watson Studio Jobs
1. In the Project, **Add asset -> Code/Script (or Notebook)** and upload this repo's `src/` and `watson/` folders and
   `data/` CSV (or point at Cloud Object Storage).
2. Create a **Job** for `watson/retrain_job.py` (or a notebook that calls `watson.retrain_job.main()`), choosing a runtime
   environment with `pip install -r requirements.txt` available.
3. Add environment variables (`WML_URL`, `WML_API_KEY`, `WML_SPACE_ID`, `WML_DEPLOYMENT_NAME`, `MIN_AUC`) as job parameters/secrets.
4. **Schedule** the job (e.g. weekly). Each run: retrain -> compare -> quality gate -> update the online deployment.
5. Use job run history as evidence of automation in your submission.

## 5. Evidence to capture for submission
Screenshots of: the Deployment Space, the deployment status "Deployed", the Test tab response, the Job schedule and a
successful job run, and the terminal output of `watson.score_watson`.

## 6. Security
Never commit `.env` or API keys (`.gitignore` already excludes them). Rotate the key if it is ever pushed by mistake.

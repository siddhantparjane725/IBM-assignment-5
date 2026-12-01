# Employee Attrition Analytics Platform - Final Technical Report

**IBM Assignment 5 - Advanced Analytics, Deployment & Enterprise Delivery**
Model trained: 2026-11-30T04:13:49+00:00 | scikit-learn 1.9.1

> **Data note:** this build used **synthetic (same schema)**. Re-run the pipeline on the real IBM HR Analytics dataset (see README) and regenerate this report before submitting; all numbers below update automatically.

## 1. Business problem
Employee attrition is costly: replacing an employee typically costs a large fraction of annual salary
(this project assumes 50%), plus lost knowledge and team disruption. HR needs to
(a) predict who is likely to leave, (b) understand *why*, and (c) act early. This platform delivers an
end-to-end solution: data -> model comparison -> deployed scoring API -> HR dashboard -> executive recommendations.

## 2. Data
1,470 employees, 31 usable features (demographics, job, compensation, satisfaction, tenure).
Target: `Attrition` (Yes/No). Overall attrition rate: **15.6%** (class imbalance, handled with
class weights and ROC-AUC as the primary metric). Constant columns (`EmployeeCount`, `Over18`, `StandardHours`)
and the identifier `EmployeeNumber` are dropped.

## 3. Methodology
* **Split:** stratified 80/20 train/test (`random_state=42`).
* **Preprocessing:** `StandardScaler` on numeric features, one-hot encoding on categoricals - inside a single
  scikit-learn `Pipeline`, so there is no train/test leakage and the same object is deployable to Watson.
* **Tuning:** `GridSearchCV`, 5-fold stratified CV, scoring = ROC-AUC, per model.
* **Model selection:** by **cross-validated** ROC-AUC on the training set only (the test set is never used to pick).
* **Final model:** the winner is refit on all data for deployment; hold-out metrics are reported below.

## 4. Advanced analytics
### 4.1 Neural network vs classical ML
A multi-layer perceptron (`MLPClassifier`) computes `h = ReLU(W1 x + b1)` ... `p = sigmoid(w_out . h + b_out)` and is
trained by minimising log-loss with L2 regularisation (`alpha`) and early stopping to control overfitting. On
small tabular HR data (~1.5k rows) neural networks have little data to learn non-linear structure from, so simpler
models are usually competitive - the comparison below tests this empirically.

### 4.2 Bayesian classification
* **Gaussian Naive Bayes:** `P(leave | x) is proportional to P(leave) * prod_j P(x_j | leave)` with Gaussian likelihoods.
* **Bayesian updating of rates (src/bayes.py):** a Beta prior centred on the company attrition rate is updated with each
  department's observed leavers/stayers: `Beta(a + k, b + n - k)`. This gives a posterior mean and 95% credible
  interval, so small departments show honest uncertainty.

| department | employees | leavers | raw_rate | posterior_mean | ci95_low | ci95_high |
|---|---|---|---|---|---|---|
| Human Resources | 67 | 14 | 0.209 | 0.197 | 0.121 | 0.286 |
| Research & Development | 953 | 147 | 0.154 | 0.154 | 0.132 | 0.178 |
| Sales | 450 | 69 | 0.153 | 0.153 | 0.122 | 0.187 |

### 4.3 Discriminant analysis (LDA / QDA)
LDA models each class as a Gaussian with a *shared* covariance matrix, giving the linear discriminant
`delta_k(x) = x' S^-1 mu_k - 0.5 mu_k' S^-1 mu_k + ln(pi_k)`; QDA allows a class-specific covariance (quadratic
boundary). **Appropriateness caveat:** both assume roughly Gaussian predictors, which one-hot and ordinal features
violate, and QDA needs regularisation (`reg_param`) because of collinear dummy columns. They are included as
comparison baselines rather than as recommended production models.

## 5. Results
| model | family | CV AUC | Test AUC | accuracy | precision | recall | f1 | Latency (ms) |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | Classical ML | 0.701 | 0.754 | 0.697 | 0.299 | 0.696 | 0.418 | 4.389 |
| LDA | Discriminant Analysis | 0.688 | 0.725 | 0.850 | 0.562 | 0.196 | 0.290 | 4.335 |
| Gaussian Naive Bayes | Bayesian | 0.678 | 0.784 | 0.854 | 0.541 | 0.435 | 0.482 | 4.712 |
| Random Forest | Classical ML | 0.671 | 0.737 | 0.813 | 0.304 | 0.152 | 0.203 | 18.200 |
| QDA | Discriminant Analysis | 0.670 | 0.778 | 0.847 | 0.529 | 0.196 | 0.286 | 4.824 |
| Gradient Boosting | Classical ML | 0.668 | 0.680 | 0.833 | 0.000 | 0.000 | 0.000 | 3.750 |
| Neural Network (MLP) | Neural Network | 0.553 | 0.732 | 0.850 | 0.750 | 0.065 | 0.120 | 5.060 |

**Selected model: Logistic Regression** (Classical ML), params `{'C': 0.01}`.
Hold-out test metrics: ROC-AUC **0.754**, accuracy 0.697, precision 0.299,
recall 0.696, F1 0.418. Confusion matrix (rows = actual Stay/Leave): `[[173, 75], [14, 32]]`.

![ROC curves](../reports/figures/roc_curves.png)

![Model comparison](../reports/figures/model_comparison.png)

## 6. Explainability
Permutation importance (drop in hold-out ROC-AUC when a feature is shuffled) on the raw features. The top drivers
are **OverTime**, **EnvironmentSatisfaction**, **MonthlyIncome**, **StockOptionLevel**, **JobLevel**.

![Top drivers](../reports/figures/feature_importance.png)

*SHAP was not used because it is an optional heavy dependency; permutation importance gives a global,
model-agnostic ranking. SHAP can be added later for per-employee explanations.*

## 7. Latency benchmark
Single-record scoring (local, in-process): mean **4.4 ms**, p95 5.9 ms,
well within a 200 ms real-time budget. Network latency of the Watson endpoint must be measured separately after deployment.

## 8. Deployment architecture (IBM Watson)
Local training (`src/train.py`) -> `Pipeline` pickled -> **Watson Machine Learning** repository -> **online deployment**
in a Deployment Space -> REST scoring endpoint (IAM bearer token) -> dashboard / HR portal. A **Watson Studio Job**
runs `watson/retrain_job.py` on a schedule: retrain, apply a quality gate (hold-out AUC >= 0.70), then update the
deployment to the new model version. See `docs/WATSON_DEPLOYMENT_GUIDE.md`.

## 9. REST API
`POST /predict`, `POST /predict/batch`, `POST /score` (WML payload format), `GET /health`, `GET /model-info`.
Status codes: 200, 400 (bad/missing fields), 401 (bad API key), 404, 500. Full documentation with request/response
examples: `docs/API_DOCUMENTATION.md`.

## 10. Dashboard
Streamlit app (`dashboard/app.py`): HR KPIs (headcount, attrition and retention rate), attrition by department,
department-wise tenure-cohort trends, employee risk categories (Low <30%, Medium, High >=60%),
workforce demographics, model-performance metrics, and a live prediction form.

## 11. Business impact (illustrative)
Employees scored High risk: **278** (19% of workforce); observed leaver rate in that
group **34%** vs 16% overall. Assuming HR retains
20% of likely leavers and replacement costs 50% of annual salary, the
estimated saving is **~$490,190 per year**. These are *assumptions* (editable in `src/config.py`), not guarantees.

## 12. Limitations
* Snapshot data: no time dimension, so "trends" are tenure cohorts, not calendar trends.
* Class-weighted models give uncalibrated probabilities; thresholds are tunable policy choices.
* Attrition drivers are associations, not proof of causation; use predictions to prioritise conversations, not to
  take adverse action. Fairness (gender, age, marital status) must be audited before real-world use.

## 13. Future enhancements
Calibrated probabilities and SHAP explanations; drift and fairness monitoring in Watson OpenScale; survey/NLP
sentiment features; time-series attrition forecasting; integration with the HRIS for automatic scoring.

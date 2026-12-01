# REST API Documentation

Base URL (local): `http://127.0.0.1:5000`   |   Content-Type: `application/json`

**Authentication:** if the environment variable `API_KEY` is set, every endpoint except `/health` requires the header
`X-API-Key: <key>`. (Watson endpoints use an IAM bearer token instead - see the end of this document.)

## Employee record (required fields)
Numeric: `Age, DailyRate, DistanceFromHome, Education, EnvironmentSatisfaction, HourlyRate, JobInvolvement, JobLevel,
JobSatisfaction, MonthlyIncome, MonthlyRate, NumCompaniesWorked, PercentSalaryHike, PerformanceRating,
RelationshipSatisfaction, StockOptionLevel, TotalWorkingYears, TrainingTimesLastYear, WorkLifeBalance, YearsAtCompany,
YearsInCurrentRole, YearsSinceLastPromotion, YearsWithCurrManager`
Categorical: `BusinessTravel, Department, EducationField, Gender, JobRole, MaritalStatus, OverTime`
A complete example is in `data/sample_request.json`.

## Endpoints

### GET /health
`200` -> `{"status":"ok","model_loaded":true}`

### GET /model-info
`200` -> `{"best_model":"...","trained_at_utc":"...","test_metrics":{...},"required_fields":[...]}`

### POST /predict - score one employee
```bash
curl -X POST http://127.0.0.1:5000/predict -H "Content-Type: application/json" \
     -H "X-API-Key: change-me" -d @data/sample_request.json
```
Response `200`:
```json
{"attrition_probability": 0.8123, "prediction": "Yes", "risk_category": "High"}
```
`risk_category`: Low (< 0.30), Medium (0.30-0.60), High (>= 0.60). `prediction` uses a 0.5 cut-off.

### POST /predict/batch - score many employees
Body: `{"employees": [ {record}, {record} ]}` -> `200`
`{"count": 2, "predictions": [ {...}, {...} ]}`

### POST /score - Watson-ML-compatible payload
```json
{"input_data": [{"fields": ["Age", "..."], "values": [[29, "..."]]}]}
```
Response `200`: `{"predictions":[{"fields":["prediction","probability"],"values":[[1,[0.19,0.81]]]}]}`

## Status codes
| Code | Meaning | Example cause |
|---|---|---|
| 200 | Success | - |
| 400 | Bad request | Body not JSON, missing field, non-numeric value in a numeric field |
| 401 | Unauthorized | Missing / wrong `X-API-Key` |
| 404 | Not found | Unknown route |
| 500 | Server error | Model file missing or unexpected failure |

Error body: `{"error": "Missing required fields: ['Age']"}`

## Watson Machine Learning endpoint
```
POST https://<region>.ml.cloud.ibm.com/ml/v4/deployments/<deployment_id>/predictions?version=2021-05-01
Authorization: Bearer <IAM access token>
Content-Type: application/json
```
1. Get a token: `POST https://iam.cloud.ibm.com/identity/token` with form data
   `apikey=<WML_API_KEY>&grant_type=urn:ibm:params:oauth:grant-type:apikey`.
2. Send the `/score`-style `input_data` payload above. `watson/score_watson.py` does both steps.

Status codes: 200 OK, 400 invalid payload/fields, 401 expired or invalid token, 500 server error.
Online scoring should respond in < 200 ms server-side; measure end-to-end latency after deployment.

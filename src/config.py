"""Central configuration: paths, feature lists, risk thresholds."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
FIG_DIR = ROOT / "reports" / "figures"

# If you download the real IBM HR dataset from Kaggle and save it here, it is used automatically.
REAL_DATA_PATH = DATA_DIR / "WA_Fn-UseC_-HR-Employee-Attrition.csv"
SYNTHETIC_DATA_PATH = DATA_DIR / "hr_attrition.csv"
SCORED_PATH = DATA_DIR / "scored_employees.csv"
MODEL_PATH = MODEL_DIR / "best_model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"
COMPARISON_PATH = MODEL_DIR / "model_comparison.csv"
IMPORTANCE_PATH = MODEL_DIR / "feature_importance.csv"
BAYES_PATH = MODEL_DIR / "bayesian_department_rates.csv"

TARGET = "Attrition"
RANDOM_STATE = 42
TEST_SIZE = 0.20

DROP_COLS = ["EmployeeNumber", "EmployeeCount", "Over18", "StandardHours"]

CATEGORICAL = ["BusinessTravel", "Department", "EducationField", "Gender",
               "JobRole", "MaritalStatus", "OverTime"]
NUMERIC = ["Age", "DailyRate", "DistanceFromHome", "Education", "EnvironmentSatisfaction",
           "HourlyRate", "JobInvolvement", "JobLevel", "JobSatisfaction", "MonthlyIncome",
           "MonthlyRate", "NumCompaniesWorked", "PercentSalaryHike", "PerformanceRating",
           "RelationshipSatisfaction", "StockOptionLevel", "TotalWorkingYears",
           "TrainingTimesLastYear", "WorkLifeBalance", "YearsAtCompany", "YearsInCurrentRole",
           "YearsSinceLastPromotion", "YearsWithCurrManager"]
FEATURES = NUMERIC + CATEGORICAL

# Probability -> HR risk category
RISK_BINS = [0.0, 0.30, 0.60, 1.0001]
RISK_LABELS = ["Low", "Medium", "High"]

# Business-impact assumptions for the executive deck (edit to match your company)
REPLACEMENT_COST_FACTOR = 0.50   # cost to replace an employee = 50% of annual salary
INTERVENTION_SUCCESS_RATE = 0.20  # share of likely leavers retained by HR action

"""Generate a synthetic dataset with the same schema as the IBM HR Analytics
Employee Attrition dataset (Kaggle: 'WA_Fn-UseC_-HR-Employee-Attrition.csv').

The sandbox used to build this project had no internet access, so this lets the whole
pipeline run end-to-end. For your submission, download the real file from Kaggle and place it
in data/ - the code will use it automatically.
"""
import numpy as np
import pandas as pd
from .config import SYNTHETIC_DATA_PATH, RANDOM_STATE

ROLES = {
    "Sales": ["Sales Executive", "Sales Representative", "Manager"],
    "Research & Development": ["Research Scientist", "Laboratory Technician", "Manufacturing Director",
                               "Healthcare Representative", "Research Director", "Manager"],
    "Human Resources": ["Human Resources", "Manager"],
}
ROLE_P = {"Sales": [0.70, 0.18, 0.12],
          "Research & Development": [0.30, 0.27, 0.15, 0.13, 0.08, 0.07],
          "Human Resources": [0.80, 0.20]}


def generate(n: int = 1470, seed: int = RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dept = rng.choice(list(ROLES), n, p=[0.303, 0.654, 0.043])
    role = np.array([rng.choice(ROLES[d], p=ROLE_P[d]) for d in dept])
    age = np.clip(rng.normal(37, 9, n).round(), 18, 60).astype(int)
    twy = np.clip(((age - 20) * rng.uniform(0.25, 0.95, n)).round(), 0, 40).astype(int)
    level = np.clip(1 + (twy / 8 + rng.normal(0, 0.8, n)).round(), 1, 5).astype(int)
    level = np.where(np.isin(role, ["Manager", "Research Director"]), np.maximum(level, 4), level)
    income = (2200 + 2900 * (level - 1) + rng.normal(0, 900, n) + 40 * twy).clip(1009, 19999).round().astype(int)
    yac = np.minimum(twy, (twy * rng.beta(2, 2.5, n)).round()).astype(int)
    yicr = np.minimum(yac, (yac * rng.beta(2, 2, n)).round()).astype(int)
    yslp = np.minimum(yac, (yac * rng.beta(1.5, 3, n)).round()).astype(int)
    ywcm = np.minimum(yac, (yac * rng.beta(2, 2, n)).round()).astype(int)
    travel = rng.choice(["Non-Travel", "Travel_Rarely", "Travel_Frequently"], n, p=[0.10, 0.71, 0.19])
    marital = rng.choice(["Single", "Married", "Divorced"], n, p=[0.32, 0.46, 0.22])
    overtime = rng.choice(["Yes", "No"], n, p=[0.283, 0.717])
    dist = np.clip(rng.gamma(1.6, 5.5, n).round(), 1, 29).astype(int)
    stock = np.where(marital == "Single", rng.choice(4, n, p=[0.75, 0.15, 0.07, 0.03]),
                     rng.choice(4, n, p=[0.35, 0.45, 0.13, 0.07]))
    ncomp = np.clip(rng.poisson(2.2, n), 0, 9)
    envsat, jobsat, wlb, relsat, jobinv = (rng.choice([1, 2, 3, 4], n, p=p) for p in (
        [0.19, 0.19, 0.31, 0.31], [0.20, 0.19, 0.30, 0.31], [0.05, 0.23, 0.61, 0.11],
        [0.19, 0.21, 0.31, 0.29], [0.06, 0.26, 0.59, 0.09]))

    z_inc = (income - income.mean()) / income.std()
    base = (0.95 * (overtime == "Yes") - 0.028 * (age - 37) - 0.45 * z_inc - 0.32 * (jobsat - 2.7)
            - 0.28 * (envsat - 2.7) - 0.30 * (wlb - 2.8) + 0.40 * (travel == "Travel_Frequently")
            - 0.12 * (travel == "Non-Travel") + 0.035 * (dist - 9) + 0.55 * (marital == "Single")
            - 0.40 * stock + 0.10 * ncomp - 0.05 * yac + 0.08 * yslp - 0.25 * (jobinv - 2.7)
            + 0.9 * (role == "Sales Representative") + 0.4 * (role == "Laboratory Technician")
            + 0.3 * (role == "Human Resources"))
    lo, hi = -8.0, 4.0          # bisection on the intercept so overall attrition is ~16%
    for _ in range(40):
        mid = (lo + hi) / 2
        if (1 / (1 + np.exp(-(base + mid)))).mean() > 0.161:
            hi = mid
        else:
            lo = mid
    p = 1 / (1 + np.exp(-(base + (lo + hi) / 2)))
    attr = np.where(rng.random(n) < p, "Yes", "No")

    return pd.DataFrame({
        "Age": age, "Attrition": attr, "BusinessTravel": travel,
        "DailyRate": rng.integers(102, 1500, n), "Department": dept, "DistanceFromHome": dist,
        "Education": rng.choice([1, 2, 3, 4, 5], n, p=[0.12, 0.19, 0.39, 0.27, 0.03]),
        "EducationField": rng.choice(["Life Sciences", "Medical", "Marketing", "Technical Degree",
                                      "Other", "Human Resources"], n, p=[0.41, 0.32, 0.11, 0.09, 0.055, 0.015]),
        "EmployeeCount": 1, "EmployeeNumber": np.arange(1, n + 1),
        "EnvironmentSatisfaction": envsat, "Gender": rng.choice(["Male", "Female"], n, p=[0.6, 0.4]),
        "HourlyRate": rng.integers(30, 101, n), "JobInvolvement": jobinv, "JobLevel": level,
        "JobRole": role, "JobSatisfaction": jobsat, "MaritalStatus": marital, "MonthlyIncome": income,
        "MonthlyRate": rng.integers(2094, 26999, n), "NumCompaniesWorked": ncomp, "Over18": "Y",
        "OverTime": overtime, "PercentSalaryHike": rng.integers(11, 26, n),
        "PerformanceRating": rng.choice([3, 4], n, p=[0.85, 0.15]), "RelationshipSatisfaction": relsat,
        "StandardHours": 80, "StockOptionLevel": stock, "TotalWorkingYears": twy,
        "TrainingTimesLastYear": np.clip(rng.poisson(2.8, n), 0, 6), "WorkLifeBalance": wlb,
        "YearsAtCompany": yac, "YearsInCurrentRole": yicr, "YearsSinceLastPromotion": yslp,
        "YearsWithCurrManager": ywcm,
    })


if __name__ == "__main__":
    df = generate()
    SYNTHETIC_DATA_PATH.parent.mkdir(exist_ok=True)
    df.to_csv(SYNTHETIC_DATA_PATH, index=False)
    print(f"Wrote {len(df)} rows to {SYNTHETIC_DATA_PATH}; attrition rate = {(df.Attrition == 'Yes').mean():.1%}")

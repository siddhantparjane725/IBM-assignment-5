"""HR KPI calculations used by the dashboard, report and presentation (pure pandas -> easy to test)."""
import numpy as np
import pandas as pd
from . import config as C


def attrition_rate(df: pd.DataFrame) -> float:
    return float((df["Attrition"] == "Yes").mean()) if len(df) else 0.0


def retention_rate(df: pd.DataFrame) -> float:
    return 1.0 - attrition_rate(df) if len(df) else 0.0


def by_department(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("Department")["Attrition"].agg(
        headcount="size", leavers=lambda s: int((s == "Yes").sum())).reset_index()
    g["attrition_rate"] = g["leavers"] / g["headcount"]
    g["retention_rate"] = 1 - g["attrition_rate"]
    return g.sort_values("attrition_rate", ascending=False)


def tenure_cohort_trend(df: pd.DataFrame) -> pd.DataFrame:
    """The dataset is a snapshot (no dates), so 'trend' = attrition across tenure cohorts per department."""
    bins = [-1, 1, 3, 5, 10, 100]
    labels = ["0-1 yrs", "2-3 yrs", "4-5 yrs", "6-10 yrs", "10+ yrs"]
    d = df.assign(tenure_band=pd.cut(df["YearsAtCompany"], bins, labels=labels))
    t = d.groupby(["tenure_band", "Department"], observed=True)["Attrition"].agg(
        headcount="size", leavers=lambda s: int((s == "Yes").sum())).reset_index()
    t["attrition_rate"] = t["leavers"] / t["headcount"]
    return t


def attrition_by(df: pd.DataFrame, col: str) -> pd.DataFrame:
    g = df.groupby(col, observed=True)["Attrition"].agg(
        headcount="size", leavers=lambda s: int((s == "Yes").sum())).reset_index()
    g["attrition_rate"] = g["leavers"] / g["headcount"]
    return g


def add_age_band(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(age_band=pd.cut(df["Age"], [17, 25, 35, 45, 55, 100],
                                     labels=["<=25", "26-35", "36-45", "46-55", "55+"]))


def risk_distribution(scored: pd.DataFrame) -> pd.DataFrame:
    d = scored["risk_category"].value_counts().reindex(C.RISK_LABELS).fillna(0).astype(int).reset_index()
    d.columns = ["risk_category", "employees"]
    d["share"] = d["employees"] / max(d["employees"].sum(), 1)
    return d


def business_impact(scored: pd.DataFrame) -> dict:
    """Illustrative ROI. Assumptions live in config.py - state them when presenting.

    Uses the OBSERVED leaver rate inside the High-risk group (not summed probabilities, because
    class-weighted models give inflated, uncalibrated probabilities).
    """
    high = scored[scored["risk_category"] == "High"]
    n_high = int(len(high))
    leavers = int((high["Attrition"] == "Yes").sum())
    annual_salary = float(high["MonthlyIncome"].mean() * 12) if n_high else 0.0
    saved = leavers * C.INTERVENTION_SUCCESS_RATE
    return {"high_risk_employees": n_high, "leavers_in_high_risk": leavers,
            "high_risk_leaver_rate": leavers / n_high if n_high else 0.0,
            "avg_annual_salary_high_risk": annual_salary, "retained_with_intervention": saved,
            "estimated_annual_saving": saved * annual_salary * C.REPLACEMENT_COST_FACTOR}


def risk_for_probability(p: float) -> str:
    return "Low" if p < C.RISK_BINS[1] else ("Medium" if p < C.RISK_BINS[2] else "High")

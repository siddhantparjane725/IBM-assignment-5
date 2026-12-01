"""Bayesian view of attrition: Beta-Binomial updating per department.

Prior  : Beta(a, b) centred on the company-wide attrition rate (prior strength = 20 'virtual' employees).
Update : observed leavers / stayers in the department.
Result : posterior mean + 95% credible interval per department - small departments (e.g. HR) get a
         wide interval, which a plain percentage hides.

Run:  python -m src.bayes
"""
import pandas as pd
from scipy import stats
from .config import BAYES_PATH, MODEL_DIR
from .preprocess import load_data

PRIOR_STRENGTH = 20


def department_posteriors(df: pd.DataFrame) -> pd.DataFrame:
    overall = (df["Attrition"] == "Yes").mean()
    a0, b0 = overall * PRIOR_STRENGTH, (1 - overall) * PRIOR_STRENGTH
    rows = []
    for dept, g in df.groupby("Department"):
        k, n = int((g["Attrition"] == "Yes").sum()), len(g)
        post = stats.beta(a0 + k, b0 + n - k)
        lo, hi = post.ppf([0.025, 0.975])
        rows.append({"department": dept, "employees": n, "leavers": k, "raw_rate": k / n,
                     "prior_mean": overall, "posterior_mean": post.mean(),
                     "ci95_low": lo, "ci95_high": hi})
    return pd.DataFrame(rows).sort_values("posterior_mean", ascending=False)


if __name__ == "__main__":
    out = department_posteriors(load_data())
    MODEL_DIR.mkdir(exist_ok=True)
    out.to_csv(BAYES_PATH, index=False)
    print(out.round(3).to_string(index=False))

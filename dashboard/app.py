"""HR Analytics Dashboard (Streamlit).   Run:  streamlit run dashboard/app.py"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

from src import config as C
from src import kpis
from src.preprocess import split_xy

st.set_page_config(page_title="HR Attrition Analytics", page_icon="📉", layout="wide")


@st.cache_data
def load_scored() -> pd.DataFrame:
    return pd.read_csv(C.SCORED_PATH)


@st.cache_data
def load_json(path):
    return json.loads(Path(path).read_text())


@st.cache_resource
def load_model():
    return joblib.load(C.MODEL_PATH)


if not (C.SCORED_PATH.exists() and C.MODEL_PATH.exists()):
    st.error("Model artefacts not found. Run `python -m src.train` first, then reload this page.")
    st.stop()

df, metrics = load_scored(), load_json(C.METRICS_PATH)
df["risk_category"] = pd.Categorical(df["risk_category"], C.RISK_LABELS, ordered=True)
RISK_COLORS = {"Low": "#2e9e5b", "Medium": "#f0a30a", "High": "#d64545"}

# ---------- sidebar filters ----------
st.sidebar.header("Filters")
depts = st.sidebar.multiselect("Department", sorted(df["Department"].unique()), default=sorted(df["Department"].unique()))
roles = st.sidebar.multiselect("Job role", sorted(df["JobRole"].unique()), default=sorted(df["JobRole"].unique()))
f = df[df["Department"].isin(depts) & df["JobRole"].isin(roles)]
st.sidebar.caption(f"Data: {metrics['data_source']}")

st.title("📉 Employee Attrition Analytics Platform")
if "synthetic" in metrics["data_source"]:
    st.warning("Running on SYNTHETIC data (same schema as the IBM HR dataset). Add the real CSV to data/ and retrain.")

# ---------- KPI row ----------
c = st.columns(5)
c[0].metric("Headcount", f"{len(f):,}")
c[1].metric("Attrition rate", f"{kpis.attrition_rate(f):.1%}")
c[2].metric("Retention rate", f"{kpis.retention_rate(f):.1%}")
c[3].metric("High-risk employees", int((f["risk_category"] == "High").sum()))
c[4].metric("Avg monthly income", f"${f['MonthlyIncome'].mean():,.0f}" if len(f) else "-")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Attrition overview", "Risk categories", "Workforce demographics", "Model performance", "Predict attrition"])

with tab1:
    a, b = st.columns(2)
    dep = kpis.by_department(f)
    a.plotly_chart(px.bar(dep, x="Department", y="attrition_rate", text=dep["attrition_rate"].map("{:.1%}".format),
                          title="Attrition rate by department").update_yaxes(tickformat=".0%"), use_container_width=True)
    trend = kpis.tenure_cohort_trend(f)
    b.plotly_chart(px.line(trend, x="tenure_band", y="attrition_rate", color="Department", markers=True,
                           title="Department-wise attrition by tenure cohort (snapshot data has no dates)"
                           ).update_yaxes(tickformat=".0%"), use_container_width=True)
    role = kpis.attrition_by(f, "JobRole").sort_values("attrition_rate")
    st.plotly_chart(px.bar(role, x="attrition_rate", y="JobRole", orientation="h", title="Attrition by job role"
                           ).update_xaxes(tickformat=".0%"), use_container_width=True)
    st.subheader("Department KPI table")
    st.dataframe(dep.style.format({"attrition_rate": "{:.1%}", "retention_rate": "{:.1%}"}), use_container_width=True)
    bay = Path(C.BAYES_PATH)
    if bay.exists():
        st.subheader("Bayesian view: posterior attrition rate with 95% credible interval")
        st.dataframe(pd.read_csv(bay).style.format({k: "{:.1%}" for k in
                     ["raw_rate", "prior_mean", "posterior_mean", "ci95_low", "ci95_high"]}), use_container_width=True)

with tab2:
    a, b = st.columns([1, 2])
    rd = kpis.risk_distribution(f)
    a.plotly_chart(px.pie(rd, names="risk_category", values="employees", hole=0.5, color="risk_category",
                          color_discrete_map=RISK_COLORS, title="Employee risk categories"), use_container_width=True)
    b.plotly_chart(px.histogram(f, x="attrition_probability", nbins=30, color="risk_category",
                                color_discrete_map=RISK_COLORS, title="Distribution of predicted attrition probability"),
                   use_container_width=True)
    st.subheader("Top 20 employees at risk")
    cols = ["EmployeeNumber", "Department", "JobRole", "Age", "MonthlyIncome", "OverTime",
            "YearsAtCompany", "attrition_probability", "risk_category"]
    st.dataframe(f.sort_values("attrition_probability", ascending=False)[cols].head(20)
                 .style.format({"attrition_probability": "{:.1%}"}), use_container_width=True)
    st.caption("Risk scores are out-of-fold predictions (each employee scored by a model that never saw them).")

with tab3:
    fa = kpis.add_age_band(f)
    a, b, c3 = st.columns(3)
    a.plotly_chart(px.histogram(fa, x="age_band", color="Attrition", barmode="group", title="Age distribution"),
                   use_container_width=True)
    b.plotly_chart(px.pie(f, names="Gender", title="Gender mix"), use_container_width=True)
    c3.plotly_chart(px.pie(f, names="MaritalStatus", title="Marital status"), use_container_width=True)
    a, b = st.columns(2)
    a.plotly_chart(px.histogram(f, x="EducationField", color="Attrition", barmode="group", title="Education field"),
                   use_container_width=True)
    b.plotly_chart(px.box(f, x="Department", y="MonthlyIncome", color="Attrition", title="Income by department"),
                   use_container_width=True)

with tab4:
    t = metrics["test_metrics"]
    st.success(f"Deployed model: **{metrics['best_model']}** ({metrics['best_model_family']}) - selected by 5-fold CV ROC-AUC")
    m = st.columns(6)
    for col, k in zip(m, ["roc_auc", "accuracy", "precision", "recall", "f1", "latency_ms_mean"]):
        col.metric(k.replace("_", " ").upper(), f"{t[k]:.3f}" if k != "latency_ms_mean" else f"{t[k]:.1f} ms")
    comp = pd.read_csv(C.COMPARISON_PATH)
    st.subheader("Neural network vs classical ML vs Bayesian vs discriminant analysis")
    st.dataframe(comp.drop(columns=["best_params"]).style.format(precision=3), use_container_width=True)
    a, b = st.columns(2)
    a.image(str(C.FIG_DIR / "roc_curves.png"))
    b.image(str(C.FIG_DIR / "feature_importance.png"))

with tab5:
    st.write("Score one employee with the trained model (same logic as the REST API).")
    X, _ = split_xy(df)
    cols = st.columns(4)
    rec = {}
    for i, name in enumerate(C.FEATURES):
        with cols[i % 4]:
            if name in C.CATEGORICAL:
                opts = sorted(df[name].unique())
                rec[name] = st.selectbox(name, opts, index=opts.index(df[name].mode()[0]))
            else:
                rec[name] = st.number_input(name, value=float(df[name].median()))
    if st.button("Predict attrition risk", type="primary"):
        p = float(load_model().predict_proba(pd.DataFrame([rec])[C.FEATURES])[:, 1][0])
        cat = kpis.risk_for_probability(p)
        st.metric("Attrition probability", f"{p:.1%}", cat)
        st.progress(min(p, 1.0))

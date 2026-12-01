"""Generate docs/TECHNICAL_REPORT.md (+ .docx via pandoc) and docs/Executive_Presentation.pptx
from the latest trained-model artefacts, so every number in the documents is reproducible.

Run:  python -m src.make_docs      (after python -m src.train and python -m src.bayes)
"""
import json
import shutil
import subprocess

import pandas as pd
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION
from pptx.util import Inches, Pt

from . import config as C
from . import kpis

DOCS = C.ROOT / "docs"
NAVY, BLUE, GREY, RED = RGBColor(0x1F, 0x3A, 0x5F), RGBColor(0x2E, 0x75, 0xB6), RGBColor(0x55, 0x55, 0x55), RGBColor(0xD6, 0x45, 0x45)


def load():
    m = json.loads(C.METRICS_PATH.read_text())
    scored = pd.read_csv(C.SCORED_PATH)
    scored["risk_category"] = pd.Categorical(scored["risk_category"], C.RISK_LABELS, ordered=True)
    return m, scored, pd.read_csv(C.COMPARISON_PATH), pd.read_csv(C.IMPORTANCE_PATH), pd.read_csv(C.BAYES_PATH)


def md_table(df: pd.DataFrame, fmt="{:.3f}") -> str:
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    rows = ["| " + " | ".join(fmt.format(v) if isinstance(v, float) else str(v) for v in r) + " |"
            for r in df.itertuples(index=False)]
    return head + "\n".join(rows)


def build_report():
    m, scored, comp, imp, bay = load()
    t, dep, imp_ = m["test_metrics"], kpis.by_department(scored), kpis.business_impact(scored)
    rd = kpis.risk_distribution(scored)
    top = ", ".join(f"**{r.feature}**" for r in imp.head(5).itertuples())
    cmp_tbl = comp[["model", "family", "cv_roc_auc", "roc_auc", "accuracy", "precision", "recall", "f1",
                    "latency_ms_mean"]].rename(columns={"cv_roc_auc": "CV AUC", "roc_auc": "Test AUC",
                                                        "latency_ms_mean": "Latency (ms)"})
    note = ("> **Data note:** this build used **" + m["data_source"] + "**. Re-run the pipeline on the real "
            "IBM HR Analytics dataset (see README) and regenerate this report before submitting; all numbers below "
            "update automatically.\n") if "synthetic" in m["data_source"] else ""
    md = f"""# Employee Attrition Analytics Platform - Final Technical Report

**IBM Assignment 5 - Advanced Analytics, Deployment & Enterprise Delivery**
Model trained: {m['trained_at_utc']} | scikit-learn {m['sklearn_version']}

{note}
## 1. Business problem
Employee attrition is costly: replacing an employee typically costs a large fraction of annual salary
(this project assumes {C.REPLACEMENT_COST_FACTOR:.0%}), plus lost knowledge and team disruption. HR needs to
(a) predict who is likely to leave, (b) understand *why*, and (c) act early. This platform delivers an
end-to-end solution: data -> model comparison -> deployed scoring API -> HR dashboard -> executive recommendations.

## 2. Data
{m['n_rows']:,} employees, 31 usable features (demographics, job, compensation, satisfaction, tenure).
Target: `Attrition` (Yes/No). Overall attrition rate: **{m['attrition_rate']:.1%}** (class imbalance, handled with
class weights and ROC-AUC as the primary metric). Constant columns (`EmployeeCount`, `Over18`, `StandardHours`)
and the identifier `EmployeeNumber` are dropped.

## 3. Methodology
* **Split:** stratified 80/20 train/test (`random_state={C.RANDOM_STATE}`).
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

{md_table(bay[['department','employees','leavers','raw_rate','posterior_mean','ci95_low','ci95_high']])}

### 4.3 Discriminant analysis (LDA / QDA)
LDA models each class as a Gaussian with a *shared* covariance matrix, giving the linear discriminant
`delta_k(x) = x' S^-1 mu_k - 0.5 mu_k' S^-1 mu_k + ln(pi_k)`; QDA allows a class-specific covariance (quadratic
boundary). **Appropriateness caveat:** both assume roughly Gaussian predictors, which one-hot and ordinal features
violate, and QDA needs regularisation (`reg_param`) because of collinear dummy columns. They are included as
comparison baselines rather than as recommended production models.

## 5. Results
{md_table(cmp_tbl)}

**Selected model: {m['best_model']}** ({m['best_model_family']}), params `{m['best_params']}`.
Hold-out test metrics: ROC-AUC **{t['roc_auc']:.3f}**, accuracy {t['accuracy']:.3f}, precision {t['precision']:.3f},
recall {t['recall']:.3f}, F1 {t['f1']:.3f}. Confusion matrix (rows = actual Stay/Leave): `{m['confusion_matrix']}`.

![ROC curves](../reports/figures/roc_curves.png)

![Model comparison](../reports/figures/model_comparison.png)

## 6. Explainability
Permutation importance (drop in hold-out ROC-AUC when a feature is shuffled) on the raw features. The top drivers
are {top}.

![Top drivers](../reports/figures/feature_importance.png)

*SHAP was not used because it is an optional heavy dependency; permutation importance gives a global,
model-agnostic ranking. SHAP can be added later for per-employee explanations.*

## 7. Latency benchmark
Single-record scoring (local, in-process): mean **{t['latency_ms_mean']:.1f} ms**, p95 {t['latency_ms_p95']:.1f} ms,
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
department-wise tenure-cohort trends, employee risk categories (Low <{C.RISK_BINS[1]:.0%}, Medium, High >={C.RISK_BINS[2]:.0%}),
workforce demographics, model-performance metrics, and a live prediction form.

## 11. Business impact (illustrative)
Employees scored High risk: **{imp_['high_risk_employees']}** ({rd.loc[2, 'share']:.0%} of workforce); observed leaver rate in that
group **{imp_['high_risk_leaver_rate']:.0%}** vs {m['attrition_rate']:.0%} overall. Assuming HR retains
{C.INTERVENTION_SUCCESS_RATE:.0%} of likely leavers and replacement costs {C.REPLACEMENT_COST_FACTOR:.0%} of annual salary, the
estimated saving is **~${imp_['estimated_annual_saving']:,.0f} per year**. These are *assumptions* (editable in `src/config.py`), not guarantees.

## 12. Limitations
* Snapshot data: no time dimension, so "trends" are tenure cohorts, not calendar trends.
* Class-weighted models give uncalibrated probabilities; thresholds are tunable policy choices.
* Attrition drivers are associations, not proof of causation; use predictions to prioritise conversations, not to
  take adverse action. Fairness (gender, age, marital status) must be audited before real-world use.

## 13. Future enhancements
Calibrated probabilities and SHAP explanations; drift and fairness monitoring in Watson OpenScale; survey/NLP
sentiment features; time-series attrition forecasting; integration with the HRIS for automatic scoring.
"""
    (DOCS / "TECHNICAL_REPORT.md").write_text(md)
    if shutil.which("pandoc"):
        subprocess.run(["pandoc", str(DOCS / "TECHNICAL_REPORT.md"), "-o", str(DOCS / "TECHNICAL_REPORT.docx"),
                        f"--resource-path={DOCS}"], check=False)


# ---------------- presentation ----------------
def _text(slide, x, y, w, h, text, size=16, bold=False, color=GREY):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; r = p.add_run(); r.text = text
    r.font.size, r.font.bold, r.font.color.rgb = Pt(size), bold, color
    return tf


def _slide(prs, title):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    bar = s.shapes.add_shape(1, 0, 0, prs.slide_width, Inches(0.9)); bar.fill.solid(); bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()
    _text(s, 0.5, 0.12, 12, 0.7, title, 28, True, RGBColor(255, 255, 255))
    return s


def _bullets(slide, items, x=0.6, y=1.4, w=12, size=24):
    tf = _text(slide, x, y, w, 5.5, items[0], size)
    for it in items[1:]:
        p = tf.add_paragraph(); r = p.add_run(); r.text = it
        r.font.size, r.font.color.rgb = Pt(size), GREY; p.space_before = Pt(10)
    tf.paragraphs[0].runs[0].text = items[0]
    for p in tf.paragraphs:
        p.runs[0].text = "•  " + p.runs[0].text.lstrip("•  ")


def build_deck():
    m, scored, comp, imp, bay = load()
    t, dep, imp_ = m["test_metrics"], kpis.by_department(scored), kpis.business_impact(scored)
    rd = kpis.risk_distribution(scored)
    prs = Presentation(); prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)

    s = prs.slides.add_slide(prs.slide_layouts[6])
    bg = s.shapes.add_shape(1, 0, 0, prs.slide_width, prs.slide_height); bg.fill.solid(); bg.fill.fore_color.rgb = NAVY
    _text(s, 0.8, 2.3, 11.5, 1.5, "Employee Attrition Analytics Platform", 44, True, RGBColor(255, 255, 255))
    _text(s, 0.8, 3.8, 11.5, 1, "Predicting and preventing attrition with IBM Watson  |  IBM Assignment 5", 22, False,
          RGBColor(0xBD, 0xD7, 0xEE))
    if "synthetic" in m["data_source"]:
        _text(s, 0.8, 6.6, 11.5, 0.5, "Figures based on synthetic data with the IBM HR schema - re-run on real data before presenting",
              12, False, RGBColor(0xBD, 0xD7, 0xEE))

    s = _slide(prs, "1. The business problem")
    _bullets(s, [f"Overall attrition is {m['attrition_rate']:.1%}: roughly 1 in {round(1 / m['attrition_rate'])} employees leaves.",
                 f"Each exit costs ~{C.REPLACEMENT_COST_FACTOR:.0%} of annual salary to replace, plus lost knowledge and morale.",
                 "HR reacts after resignations - it cannot see who is at risk or why.",
                 "Goal: predict risk early, explain the drivers, and target retention actions."])

    s = _slide(prs, "2. HR analytics workflow")
    steps = ["HR data", "Clean & prepare", "Compare 7 models", "Select by CV AUC", "Deploy on Watson ML", "REST API + Dashboard"]
    for i, st in enumerate(steps):
        b = s.shapes.add_shape(5, Inches(0.5 + i * 2.1), Inches(2.8), Inches(1.9), Inches(1.4))
        b.fill.solid(); b.fill.fore_color.rgb = BLUE; b.line.fill.background()
        tf = b.text_frame; tf.word_wrap = True; tf.text = st; tf.paragraphs[0].runs[0].font.size = Pt(18)
        tf.paragraphs[0].runs[0].font.color.rgb = RGBColor(255, 255, 255); tf.paragraphs[0].runs[0].font.bold = True
    _text(s, 0.6, 5.0, 12, 1, "A Watson Studio Job retrains on a schedule and redeploys only if the new model passes a quality gate.", 20)

    s = _slide(prs, "3. Workforce snapshot by department")
    cd = CategoryChartData(); cd.categories = list(dep["Department"]); cd.add_series("Attrition rate", [round(v * 100, 1) for v in dep["attrition_rate"]])
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.2), Inches(7.2), Inches(5.6), cd)
    ch = gf.chart; ch.has_legend = False; ch.has_title = True; ch.chart_title.text_frame.text = "Attrition rate by department (%)"
    ch.plots[0].has_data_labels = True; ch.plots[0].series[0].format.fill.solid(); ch.plots[0].series[0].format.fill.fore_color.rgb = BLUE
    _bullets(s, [f"Headcount: {len(scored):,}", f"Retention rate: {kpis.retention_rate(scored):.1%}",
                 f"Highest attrition: {dep.iloc[0]['Department']} ({dep.iloc[0]['attrition_rate']:.1%})",
                 "Small departments need credible intervals, not just raw %"], x=8.2, y=1.6, w=4.8, size=20)

    s = _slide(prs, "4. Model comparison: NN vs classical vs Bayesian vs discriminant")
    cd = CategoryChartData(); sc = comp.sort_values("roc_auc", ascending=False)
    cd.categories = list(sc["model"]); cd.add_series("Test ROC-AUC", [round(v, 3) for v in sc["roc_auc"]])
    gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.6), Inches(1.2), Inches(7.4), Inches(5.6), cd)
    ch = gf.chart; ch.has_legend = False; ch.plots[0].has_data_labels = True
    ch.plots[0].series[0].format.fill.solid(); ch.plots[0].series[0].format.fill.fore_color.rgb = BLUE
    ch.category_axis.reverse_order = True
    _bullets(s, [f"Deployed: {m['best_model']} (best 5-fold CV AUC {m['cv_roc_auc']:.3f})",
                 f"Hold-out AUC {t['roc_auc']:.2f}, recall {t['recall']:.2f}, precision {t['precision']:.2f}",
                 f"Neural network test AUC {comp.loc[comp['model'].str.startswith('Neural'), 'roc_auc'].iloc[0]:.2f} vs best test AUC {comp['roc_auc'].max():.2f}",
                 f"Scoring latency ~{t['latency_ms_mean']:.0f} ms"], x=8.3, y=1.6, w=4.7, size=20)

    s = _slide(prs, "5. Key insights: what drives attrition")
    top = imp.head(6)
    cd = CategoryChartData(); cd.categories = list(top["feature"]); cd.add_series("Importance", [round(v, 4) for v in top["importance"]])
    gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.6), Inches(1.2), Inches(7.4), Inches(5.6), cd)
    gf.chart.has_legend = False; gf.chart.category_axis.reverse_order = True
    gf.chart.plots[0].series[0].format.fill.solid(); gf.chart.plots[0].series[0].format.fill.fore_color.rgb = NAVY
    _bullets(s, ["Permutation importance on held-out data", "Top drivers: " + ", ".join(imp.head(3)["feature"]),
                 "Drivers are associations, not proof of cause"], x=8.3, y=1.6, w=4.7, size=20)

    s = _slide(prs, "6. Employee risk categories")
    cd = CategoryChartData(); cd.categories = list(rd["risk_category"]); cd.add_series("Employees", list(rd["employees"]))
    gf = s.shapes.add_chart(XL_CHART_TYPE.PIE, Inches(0.6), Inches(1.2), Inches(6.5), Inches(5.6), cd)
    gf.chart.has_legend = True; gf.chart.legend.position = XL_LEGEND_POSITION.BOTTOM; gf.chart.legend.include_in_layout = False
    gf.chart.plots[0].has_data_labels = True
    for i, col in enumerate([RGBColor(0x2E, 0x9E, 0x5B), RGBColor(0xF0, 0xA3, 0x0A), RED]):
        pt = gf.chart.plots[0].series[0].points[i]; pt.format.fill.solid(); pt.format.fill.fore_color.rgb = col
    _bullets(s, [f"{imp_['high_risk_employees']} employees flagged High risk",
                 f"Observed leaver rate in High group: {imp_['high_risk_leaver_rate']:.0%} vs {m['attrition_rate']:.0%} overall",
                 "Out-of-fold scoring: no employee scored by a model that saw them"], x=7.5, y=1.6, w=5.5, size=20)

    s = _slide(prs, "7. Business recommendations")
    _bullets(s, ["Run stay-interviews with every High-risk employee within 30 days.",
                 "Act on the top model drivers: " + ", ".join(imp.head(3)["feature"]) + ".",
                 "Review workload and work-life balance in the highest-risk teams.",
                 "Check pay competitiveness and promotion paths for early-tenure, low-income roles.",
                 "Review the dashboard monthly; HR owns the follow-up list."])

    s = _slide(prs, "8. Expected organisational impact")
    _bullets(s, [f"Assumption: HR retains {C.INTERVENTION_SUCCESS_RATE:.0%} of likely leavers in the High-risk group.",
                 f"Assumption: replacement cost = {C.REPLACEMENT_COST_FACTOR:.0%} of annual salary.",
                 f"Estimated saving: ~${imp_['estimated_annual_saving']:,.0f} per year.",
                 "Also: faster hiring pipeline planning, better manager coaching, higher engagement.",
                 "Figures are illustrative - validate with HR finance before committing targets."])

    s = _slide(prs, "9. Architecture & deployment")
    _bullets(s, ["Data (CSV / Cloud Object Storage) -> Watson Studio training environment",
                 "Pipeline stored in Watson Machine Learning -> online deployment in a Deployment Space",
                 "REST endpoint secured with IAM token; local Flask API mirrors the same contract",
                 "Watson Studio Job: scheduled retrain -> quality gate (AUC >= 0.70) -> redeploy",
                 "Dashboard (Streamlit) shows KPIs, risk lists and model health"])

    s = _slide(prs, "10. Future enhancements")
    _bullets(s, ["Calibrated probabilities and SHAP explanations per employee",
                 "Drift and fairness monitoring (e.g. Watson OpenScale)",
                 "Survey/text sentiment features and calendar-based attrition forecasting",
                 "HRIS integration for automatic monthly scoring and alerts",
                 "A/B test retention interventions to measure true uplift"])
    prs.save(DOCS / "Executive_Presentation.pptx")


if __name__ == "__main__":
    DOCS.mkdir(exist_ok=True)
    build_report(); build_deck()
    print("Generated docs in", DOCS)

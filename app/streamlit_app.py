"""
Employee Performance Predictor using Data Analytics
===================================================
Professional Streamlit dashboard (12 sections).

Run:  streamlit run app/streamlit_app.py

Developed by Mohammad Tashfeen
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src import config                                             # noqa: E402
from src.recommendations import (generate_recommendations,         # noqa: E402
                                 safety_check)

st.set_page_config(
    page_title="Employee Performance Predictor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

BAND_COLORS = {"Low": "#e74c3c", "Medium": "#f39c12", "High": "#27ae60"}

CUSTOM_CSS = """
<style>
    .block-container {padding-top: 1.6rem; padding-bottom: 3.5rem;}
    section[data-testid="stSidebar"] {background: linear-gradient(180deg,#12263f 0%,#1c3a5e 100%);}
    section[data-testid="stSidebar"] * {color: #eaf0f7 !important;}
    .epp-hero {
        background: linear-gradient(120deg,#12263f 0%,#1c528c 55%,#2c6e9e 100%);
        padding: 1.4rem 1.8rem; border-radius: 14px; color: #ffffff;
        margin-bottom: 1.1rem;
    }
    .epp-hero h1 {color:#ffffff; margin:0 0 .35rem 0; font-size:2.05rem;}
    .epp-hero p {color:#d9e6f5; margin:0; font-size:1.02rem;}
    .epp-card {
        background:#ffffff; border:1px solid #e3e9f0; border-radius:12px;
        padding:0.95rem 1.15rem; box-shadow:0 1px 3px rgba(18,38,63,.08);
    }
    .epp-note {
        background:#f2f7fc; border-left:5px solid #2c6e9e; padding:.75rem 1rem;
        border-radius:8px; color:#1b3a5c; font-size:.92rem;
    }
    .epp-warn {
        background:#fdf3e7; border-left:5px solid #e67e22; padding:.75rem 1rem;
        border-radius:8px; color:#7a4a12; font-size:.92rem;
    }
    .epp-footer {
        position:fixed; left:0; bottom:0; width:100%;
        background:#12263f; color:#cfe0f1; text-align:center;
        padding:.55rem 0; font-size:.9rem; z-index:999;
    }
    .epp-tag {display:inline-block; padding:.18rem .65rem; border-radius:999px;
        font-size:.78rem; font-weight:600; margin-right:.35rem;}
    div[data-testid="stMetric"] {
        background:#ffffff; border:1px solid #e3e9f0; border-radius:12px;
        padding:.75rem .95rem; box-shadow:0 1px 3px rgba(18,38,63,.07);
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

FOOTER_HTML = (
    '<div class="epp-footer">Employee Performance Predictor using Data Analytics'
    ' &nbsp;|&nbsp; <b>Developed by Mohammad Tashfeen</b></div>')
st.markdown(FOOTER_HTML, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached data loaders
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_processed() -> pd.DataFrame:
    return pd.read_csv(config.PROCESSED_DATA_PATH)


@st.cache_data(show_spinner=False)
def load_raw() -> pd.DataFrame:
    return pd.read_csv(config.RAW_DATA_PATH)


@st.cache_data(show_spinner=False)
def load_metrics() -> dict:
    return json.loads(config.METRICS_PATH.read_text())


@st.cache_data(show_spinner=False)
def load_quality_report() -> dict:
    return json.loads(config.QUALITY_REPORT_PATH.read_text())


@st.cache_data(show_spinner=False)
def load_test_predictions() -> pd.DataFrame:
    return pd.read_csv(config.TEST_PREDICTIONS_PATH)


@st.cache_data(show_spinner=False)
def load_perm_importance() -> pd.DataFrame:
    return pd.read_csv(config.PERM_IMPORTANCE_PATH)


@st.cache_data(show_spinner=False)
def load_fairness() -> pd.DataFrame:
    return pd.read_csv(config.FAIRNESS_REPORT_PATH)


@st.cache_data(show_spinner=False)
def load_recommendations() -> pd.DataFrame:
    return pd.read_csv(config.RECOMMENDATIONS_PATH)


@st.cache_resource(show_spinner=False)
def load_model():
    return joblib.load(config.MODEL_PATH)


@st.cache_data(show_spinner=False)
def load_quality_frame() -> pd.DataFrame:
    from src.data_validation import quality_report_frame
    return quality_report_frame(load_quality_report())


def artifacts_ready() -> bool:
    return (config.PROCESSED_DATA_PATH.exists() and config.MODEL_PATH.exists()
            and config.METRICS_PATH.exists())


def hero(title: str, subtitle: str):
    st.markdown(f'<div class="epp-hero"><h1>{title}</h1><p>{subtitle}</p></div>',
                unsafe_allow_html=True)


def note(text: str, kind: str = "note"):
    st.markdown(f'<div class="epp-{kind}">{text}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 1. Overview dashboard
# ---------------------------------------------------------------------------
def render_overview():
    hero("Employee Performance Predictor",
         "Data-driven people analytics — estimating next-cycle performance bands "
         "(High / Medium / Low) to support coaching, learning and workforce planning.")

    df = load_processed()
    metrics = load_metrics()
    best = metrics["best_model_name"]
    m = metrics["metrics"][best]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Employee records", f"{len(df):,}")
    c2.metric("Unique employees", f"{df['employee_id'].nunique():,}")
    c3.metric("Best model", "Random Forest" if "Random Forest" in best else "Logistic Regression")
    c4.metric("Test macro-F1", f"{m['macro_f1']:.3f}",
              help="Model-selection metric on the untouched test set")

    c5, c6, c7, c8 = st.columns(4)
    dist = df[config.TARGET].value_counts().reindex(config.CLASS_ORDER)
    c5.metric("High band", f"{dist['High']:,}", f"{dist['High']/len(df):.0%} of rows")
    c6.metric("Medium band", f"{dist['Medium']:,}", f"{dist['Medium']/len(df):.0%} of rows")
    c7.metric("Low band", f"{dist['Low']:,}", f"{dist['Low']/len(df):.0%} of rows")
    c8.metric("Model accuracy", f"{m['accuracy']:.3f}")

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Performance band distribution")
        dist_df = dist.reset_index()
        dist_df.columns = ["Band", "Rows"]
        fig = px.bar(dist_df, x="Band", y="Rows", color="Band",
                     color_discrete_map=BAND_COLORS, text="Rows")
        fig.update_layout(height=360, showlegend=False,
                          margin=dict(t=30, b=10))
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Model at a glance")
        st.markdown(f"""
        **Production model:** {best}

        | Metric | Score |
        |---|---|
        | Accuracy | {m['accuracy']:.3f} |
        | Macro precision | {m['macro_precision']:.3f} |
        | Macro recall | {m['macro_recall']:.3f} |
        | **Macro F1** | **{m['macro_f1']:.3f}** |
        """)
        note("Predictions are <b>decision-support only</b>. They must never replace "
             "professional HR judgement and must not be used for automated "
             "high-impact employment decisions.")

    st.subheader("What this application does")
    k1, k2, k3 = st.columns(3)
    k1.markdown('<div class="epp-card"><h4>📈 Analyse</h4><p>Explore workforce '
                'signals — delivery, quality, training, attendance and feedback — '
                'and how they relate to performance bands.</p></div>',
                unsafe_allow_html=True)
    k2.markdown('<div class="epp-card"><h4>🤖 Predict</h4><p>Estimate the '
                'upcoming performance band (High / Medium / Low) with a validated, '
                'group-aware machine-learning pipeline.</p></div>',
                unsafe_allow_html=True)
    k3.markdown('<div class="epp-card"><h4>🌱 Support</h4><p>Turn model drivers '
                'into constructive development suggestions that a human reviews '
                'and adapts.</p></div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 2. Employee dataset
# ---------------------------------------------------------------------------
def render_dataset():
    hero("Employee Dataset", "Explore the synthetic workforce records — "
         "filter, search and export.")
    note("🔒 This dataset is <b>synthetic</b> (generated for demonstration). It does "
         "not describe real employees. Gender appears only for fairness auditing and "
         "is never used by the model.", "warn")

    df = load_processed()
    f1, f2, f3, f4 = st.columns([1, 1, 1, 1])
    depts = ["All"] + sorted(df["department"].dropna().unique().tolist())
    levels = ["All"] + sorted(df["job_level"].dropna().unique().tolist())
    bands = ["All"] + config.CLASS_ORDER
    dept = f1.selectbox("Department", depts)
    level = f2.selectbox("Job level", levels)
    band = f3.selectbox("Performance band", bands)
    search = f4.text_input("Employee ID search", placeholder="e.g. E0042")

    view = df.copy()
    if dept != "All":
        view = view[view["department"] == dept]
    if level != "All":
        view = view[view["job_level"] == level]
    if band != "All":
        view = view[view[config.TARGET] == band]
    if search.strip():
        view = view[view["employee_id"].str.contains(search.strip(), case=False,
                                                     na=False)]

    st.caption(f"Showing {len(view):,} of {len(df):,} rows")
    st.dataframe(view, use_container_width=True, height=420)

    if len(view):
        csv = view.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download filtered rows as CSV", csv,
                           "employee_dataset_filtered.csv", "text/csv")
    else:
        st.warning("No rows match the current filters. Try widening the selection.")

    with st.expander("Dataset schema (feature groups)"):
        st.markdown("""
        | Group | Columns |
        |---|---|
        | Identity | employee_id, cycle_id |
        | Demographics | age, gender *(audit only)*, education |
        | Role context | department, job_level, experience_years, manager_tenure_years |
        | Work signals | projects_count, avg_task_delay_days, on_time_delivery_rate |
        | Quality | bug_count, code_review_score, qa_defect_density |
        | Productivity | story_points_completed, billable_hours_ratio |
        | Engagement | training_hours, certifications_count, internal_hackathons_participated |
        | Attendance | sick_days, unplanned_absences, avg_login_hours |
        | Feedback | peer_feedback_score, manager_score_prev, kudos_count |
        | HR signals | promotions_in_2y, salary_percentile_band |
        | Target | perf_band_next (Low / Medium / High) |
        """)


# ---------------------------------------------------------------------------
# 3. Data quality
# ---------------------------------------------------------------------------
def render_quality():
    hero("Data Quality", "Automated validation of the raw dataset — missing values, "
         "duplicates, invalid values and category checks.")
    report = load_quality_report()
    qframe = load_quality_frame()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows (raw)", f"{report['n_rows']:,}")
    c2.metric("Columns", f"{report['n_columns']}")
    c3.metric("Quality score", f"{report['quality_score_pct']}%")
    c4.metric("Duplicate rows", f"{report['duplicates']['exact_duplicate_rows']}")

    st.subheader("Validation checks")
    st.dataframe(qframe, use_container_width=True, height=380)

    st.subheader("Missing values (raw dataset)")
    miss = report.get("missing_pct", {})
    if miss:
        md = pd.Series(miss).sort_values(ascending=False).reset_index()
        md.columns = ["Column", "% missing"]
        fig = px.bar(md, x="% missing", y="Column", orientation="h",
                     color="% missing", color_continuous_scale="Purples")
        fig.update_layout(height=380, margin=dict(t=20, b=10))
        st.plotly_chart(fig, use_container_width=True)
    note("Missing values are imputed inside the training pipeline (median for "
         "numerics, most-frequent for categoricals) — fitted on training data only. "
         "Out-of-range values are converted to NaN before imputation, and exact "
         "duplicate rows are removed.")


# ---------------------------------------------------------------------------
# 4. Exploratory analysis
# ---------------------------------------------------------------------------
def render_eda():
    hero("Exploratory Analysis", "Distributions and associations across workforce "
         "signals — patterns only, never proof of causation.")
    df = load_processed()

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["📊 Overview", "🏢 Department & level", "📚 Training & projects",
         "⏱️ Delivery & workload", "💬 Feedback & attendance"])

    with tab1:
        fig = px.histogram(df, x="experience_years", color=config.TARGET,
                           color_discrete_map=BAND_COLORS, nbins=28,
                           barmode="overlay", opacity=0.68,
                           title="Experience distribution by performance band")
        fig.update_layout(height=390, margin=dict(t=45, b=10))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Reads as association only: bands differ in their experience "
                   "spread, which the model may use among many other signals.")

    with tab2:
        ct = (pd.crosstab(df["department"], df[config.TARGET], normalize="index")
              .reindex(columns=config.CLASS_ORDER, fill_value=0).reset_index()
              .melt(id_vars="department", var_name="Band", value_name="Share"))
        fig = px.bar(ct, x="department", y="Share", color="Band",
                     color_discrete_map=BAND_COLORS, barmode="stack",
                     title="Band mix by department (share of department)")
        fig.update_layout(height=400, yaxis_tickformat=".0%", margin=dict(t=45, b=10))
        st.plotly_chart(fig, use_container_width=True)

        ct2 = (pd.crosstab(df["job_level"], df[config.TARGET], normalize="index")
               .reindex(columns=config.CLASS_ORDER, fill_value=0).reset_index()
               .melt(id_vars="job_level", var_name="Band", value_name="Share"))
        fig2 = px.bar(ct2, x="job_level", y="Share", color="Band",
                      color_discrete_map=BAND_COLORS, barmode="stack",
                      title="Band mix by job level")
        fig2.update_layout(height=380, yaxis_tickformat=".0%", margin=dict(t=45, b=10))
        st.plotly_chart(fig2, use_container_width=True)

    with tab3:
        fig = px.box(df, x=config.TARGET, y="training_hours", color=config.TARGET,
                     color_discrete_map=BAND_COLORS,
                     title="Training hours by band (last 12 months)")
        fig.update_layout(height=390, showlegend=False, margin=dict(t=45, b=10))
        st.plotly_chart(fig, use_container_width=True)
        fig2 = px.violin(df, x=config.TARGET, y="story_points_completed",
                         color=config.TARGET, color_discrete_map=BAND_COLORS,
                         box=True, title="Project output (story points) by band")
        fig2.update_layout(height=390, showlegend=False, margin=dict(t=45, b=10))
        st.plotly_chart(fig2, use_container_width=True)

    with tab4:
        fig = px.box(df, x=config.TARGET, y="avg_task_delay_days",
                     color=config.TARGET, color_discrete_map=BAND_COLORS,
                     title="Average task delay (days) by band")
        fig.update_layout(height=380, showlegend=False, margin=dict(t=45, b=10))
        st.plotly_chart(fig, use_container_width=True)
        sample = df.sample(min(800, len(df)), random_state=config.SEED)
        fig2 = px.scatter(sample, x="projects_count", y="on_time_delivery_rate",
                          color=config.TARGET, color_discrete_map=BAND_COLORS,
                          opacity=0.62,
                          title="Projects vs on-time delivery (association only)")
        fig2.update_layout(height=390, margin=dict(t=45, b=10))
        st.plotly_chart(fig2, use_container_width=True)

    with tab5:
        fig = px.box(df, x=config.TARGET, y="manager_score_prev",
                     color=config.TARGET, color_discrete_map=BAND_COLORS,
                     title="Previous manager score by band")
        fig.update_layout(height=380, showlegend=False, margin=dict(t=45, b=10))
        st.plotly_chart(fig, use_container_width=True)
        fig2 = px.box(df, x=config.TARGET, y="unplanned_absences",
                      color=config.TARGET, color_discrete_map=BAND_COLORS,
                      title="Unplanned absences by band")
        fig2.update_layout(height=380, showlegend=False, margin=dict(t=45, b=10))
        st.plotly_chart(fig2, use_container_width=True)

    with st.expander("📐 Numerical correlation heatmap (static chart)"):
        path = config.GRAPHS_DIR / "12_correlation_heatmap.png"
        if path.exists():
            st.image(str(path))
        st.caption("Correlation describes association in this dataset — it does "
                   "not establish causation.")


# ---------------------------------------------------------------------------
# 5. Performance distribution
# ---------------------------------------------------------------------------
def render_distribution():
    hero("Performance Distribution", "How the High / Medium / Low bands spread "
         "across the workforce.")
    df = load_processed()

    counts = df[config.TARGET].value_counts().reindex(config.CLASS_ORDER)
    c1, c2 = st.columns([1, 2])
    with c1:
        fig = go.Figure(go.Pie(labels=counts.index, values=counts.values,
                               hole=0.55,
                               marker=dict(colors=[BAND_COLORS[b] for b in counts.index])))
        fig.update_layout(title="Overall band share", height=380,
                          margin=dict(t=45, b=10), showlegend=True)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        dept_counts = (df.groupby(["department", config.TARGET]).size()
                       .reset_index(name="Rows"))
        fig = px.bar(dept_counts, x="department", y="Rows", color=config.TARGET,
                     color_discrete_map=BAND_COLORS, barmode="stack",
                     title="Band counts by department")
        fig.update_layout(height=380, margin=dict(t=45, b=10))
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Band statistics for key numeric signals")
    sig_cols = ["experience_years", "training_hours", "projects_count",
                "on_time_delivery_rate", "avg_task_delay_days",
                "manager_score_prev", "peer_feedback_score"]
    agg = df.groupby(config.TARGET)[sig_cols].mean().reindex(config.CLASS_ORDER).round(2)
    st.dataframe(agg, use_container_width=True)
    st.caption("Means describe this synthetic population only. Differences are "
               "associations, not causal effects.")


# ---------------------------------------------------------------------------
# 6. Model training and evaluation
# ---------------------------------------------------------------------------
def render_model():
    hero("Model Training & Evaluation",
         "Baseline Logistic Regression vs tuned Random Forest — group-aware, "
         "stratified, evaluated on an untouched test set.")
    metrics = load_metrics()
    cv = metrics["cv"]

    st.subheader("Test-set comparison (untouched hold-out)")
    rows = []
    for name, m in metrics["metrics"].items():
        rows.append({"Model": name, "Accuracy": m["accuracy"],
                     "Macro-Precision": m["macro_precision"],
                     "Macro-Recall": m["macro_recall"],
                     "Macro-F1": m["macro_f1"]})
    cmp_df = pd.DataFrame(rows)
    st.dataframe(cmp_df, use_container_width=True, hide_index=True)

    fig = px.bar(cmp_df.melt(id_vars="Model", var_name="Metric", value_name="Score"),
                 x="Metric", y="Score", color="Model", barmode="group",
                 range_y=[0, 1], title="Model comparison")
    fig.update_layout(height=380, margin=dict(t=45, b=10))
    st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Cross-validation (macro-F1)")
        cv_rows = [{"Model": k, "CV mean": v["mean"], "CV std": v["std"]}
                   for k, v in cv.items()]
        st.dataframe(pd.DataFrame(cv_rows), use_container_width=True, hide_index=True)
        rf_cv = cv.get("Random Forest (tuned)", {})
        if rf_cv.get("best_params"):
            st.code(json.dumps(rf_cv["best_params"], indent=2))
    with c2:
        st.subheader("Split summary")
        st.markdown(f"""
        - Training rows: **{metrics['n_train_rows']:,}** ({metrics['n_train_employees']} employees)
        - Test rows: **{metrics['n_test_rows']:,}** ({metrics['n_test_employees']} employees)
        - Features used: **{len(metrics['features_used'])}**
        - Selection metric: **macro-F1** (classes weighted equally)
        - CV: StratifiedGroupKFold (k={config.CV_SPLITS}) — no employee in two folds
        """)

    st.subheader("Confusion matrices")
    cm_cols = st.columns(len(metrics["metrics"]))
    for col, (name, m) in zip(cm_cols, metrics["metrics"].items()):
        cm = np.array(m["confusion_matrix"])
        fig = go.Figure(go.Heatmap(z=cm, x=config.CLASS_ORDER,
                                   y=config.CLASS_ORDER, colorscale="Blues",
                                   text=cm, texttemplate="%{text}",
                                   hoverinfo="skip"))
        fig.update_layout(title=name, height=360, xaxis_title="Predicted",
                          yaxis_title="Actual", margin=dict(t=45, b=10))
        col.plotly_chart(fig, use_container_width=True)

    st.subheader("Classification report (best model)")
    best = metrics["best_model_name"]
    st.code(metrics["metrics"][best]["classification_report_text"])

    with st.expander("🧮 Retrain models (runs the full grid search, ~1 minute)"):
        st.write("Re-runs data split, GridSearchCV and evaluation using the same "
                 "reproducible configuration, then refreshes all artefacts.")
        if st.button("▶️ Run full retraining now", type="primary"):
            with st.spinner("Training models — please wait…"):
                from src.model_training import train_and_evaluate
                res = train_and_evaluate()
            st.success(f"Retrained: {res['best_model_name']} — test macro-F1 "
                       f"{res['best_macro_f1_test']:.4f}")
            st.cache_data.clear()
            st.cache_resource.clear()
            st.rerun()


# ---------------------------------------------------------------------------
# 7. Prediction simulator
# ---------------------------------------------------------------------------
def _simulator_defaults() -> dict:
    df = load_processed()
    nums = {c: float(df[c].median()) for c in config.NUMERIC_COLS if c in df.columns}
    cats = {c: df[c].mode().iloc[0] for c in config.CATEGORICAL_COLS if c in df.columns}
    return nums, cats


NUM_LABELS = {
    "age": ("Age (years)", 18, 65, 1.0),
    "experience_years": ("Experience (years)", 0, 45, 0.5),
    "manager_tenure_years": ("Manager tenure (years)", 0, 40, 0.5),
    "projects_count": ("Projects completed", 0, 40, 1),
    "avg_task_delay_days": ("Avg task delay (days)", -10, 60, 0.5),
    "on_time_delivery_rate": ("On-time delivery rate (0–1)", 0.0, 1.0, 0.01),
    "bug_count": ("Bug count", 0, 100, 1),
    "code_review_score": ("Code review score (0–5)", 0.0, 5.0, 0.1),
    "qa_defect_density": ("QA defect density", 0.0, 1.0, 0.01),
    "story_points_completed": ("Story points completed", 0, 250, 1),
    "billable_hours_ratio": ("Billable hours ratio (0–1)", 0.0, 1.0, 0.01),
    "training_hours": ("Training hours (12 months)", 0, 240, 1.0),
    "certifications_count": ("Certifications earned", 0, 20, 1),
    "internal_hackathons_participated": ("Hackathons participated", 0, 15, 1),
    "sick_days": ("Sick days", 0, 60, 1),
    "unplanned_absences": ("Unplanned absences", 0, 40, 1),
    "avg_login_hours": ("Avg login hours / day", 3.0, 16.0, 0.1),
    "peer_feedback_score": ("Peer feedback score (0–5)", 0.0, 5.0, 0.1),
    "manager_score_prev": ("Previous manager score (0–5)", 0.0, 5.0, 0.1),
    "kudos_count": ("Kudos received", 0, 50, 1),
    "promotions_in_2y": ("Promotions in last 2 years", 0, 2, 1),
    "salary_percentile_band": ("Salary percentile band (0–1)", 0.0, 1.0, 0.01),
}


def render_simulator():
    hero("Employee Prediction Simulator",
         "Enter employee indicators to estimate the next performance band, with "
         "probabilities, explanation and supportive suggestions.")
    note("🧪 <b>Simulation only.</b> Values describe a hypothetical employee. "
         "The output is decision-support — a qualified human must review any "
         "interpretation.", "warn")

    nums, cats = _simulator_defaults()

    with st.form("prediction_form"):
        st.markdown("##### 🧑‍💼 Profile & role")
        c1, c2, c3, c4 = st.columns(4)
        age = c1.number_input(label=NUM_LABELS["age"][0], min_value=float(NUM_LABELS["age"][1]), max_value=float(NUM_LABELS["age"][2]), step=float(NUM_LABELS["age"][3]), value=float(nums["age"]))
        edu = c2.selectbox("Education", config.ALLOWED_CATEGORIES["education"],
                           index=config.ALLOWED_CATEGORIES["education"].index(cats["education"]))
        dept = c3.selectbox("Department", config.ALLOWED_CATEGORIES["department"],
                            index=config.ALLOWED_CATEGORIES["department"].index(cats["department"]))
        lvl = c4.selectbox("Job level", config.ALLOWED_CATEGORIES["job_level"],
                           index=config.ALLOWED_CATEGORIES["job_level"].index(cats["job_level"]))
        c5, c6, c7 = st.columns(3)
        exp = c5.number_input(label=NUM_LABELS["experience_years"][0], min_value=float(NUM_LABELS["experience_years"][1]), max_value=float(NUM_LABELS["experience_years"][2]), step=float(NUM_LABELS["experience_years"][3]), value=float(nums["experience_years"]))
        mgr_ten = c6.number_input(label=NUM_LABELS["manager_tenure_years"][0], min_value=float(NUM_LABELS["manager_tenure_years"][1]), max_value=float(NUM_LABELS["manager_tenure_years"][2]), step=float(NUM_LABELS["manager_tenure_years"][3]), value=float(nums["manager_tenure_years"]))
        salary = c7.number_input(label=NUM_LABELS["salary_percentile_band"][0], min_value=float(NUM_LABELS["salary_percentile_band"][1]), max_value=float(NUM_LABELS["salary_percentile_band"][2]), step=float(NUM_LABELS["salary_percentile_band"][3]), value=float(nums["salary_percentile_band"]))

        st.markdown("##### 💼 Work signals")
        r1c1, r1c2, r1c3, r1c4 = st.columns(4)
        projects = r1c1.number_input(label=NUM_LABELS["projects_count"][0], min_value=float(NUM_LABELS["projects_count"][1]), max_value=float(NUM_LABELS["projects_count"][2]), step=float(NUM_LABELS["projects_count"][3]), value=float(nums["projects_count"]))
        delay = r1c2.number_input(label=NUM_LABELS["avg_task_delay_days"][0], min_value=float(NUM_LABELS["avg_task_delay_days"][1]), max_value=float(NUM_LABELS["avg_task_delay_days"][2]), step=float(NUM_LABELS["avg_task_delay_days"][3]), value=float(nums["avg_task_delay_days"]))
        otd = r1c3.number_input(label=NUM_LABELS["on_time_delivery_rate"][0], min_value=float(NUM_LABELS["on_time_delivery_rate"][1]), max_value=float(NUM_LABELS["on_time_delivery_rate"][2]), step=float(NUM_LABELS["on_time_delivery_rate"][3]), value=float(nums["on_time_delivery_rate"]))
        sp = r1c4.number_input(label=NUM_LABELS["story_points_completed"][0], min_value=float(NUM_LABELS["story_points_completed"][1]), max_value=float(NUM_LABELS["story_points_completed"][2]), step=float(NUM_LABELS["story_points_completed"][3]), value=float(nums["story_points_completed"]))
        r2c1, r2c2, r2c3, r2c4 = st.columns(4)
        bugs = r2c1.number_input(label=NUM_LABELS["bug_count"][0], min_value=float(NUM_LABELS["bug_count"][1]), max_value=float(NUM_LABELS["bug_count"][2]), step=float(NUM_LABELS["bug_count"][3]), value=float(nums["bug_count"]))
        crs = r2c2.number_input(label=NUM_LABELS["code_review_score"][0], min_value=float(NUM_LABELS["code_review_score"][1]), max_value=float(NUM_LABELS["code_review_score"][2]), step=float(NUM_LABELS["code_review_score"][3]), value=float(nums["code_review_score"]))
        qad = r2c3.number_input(label=NUM_LABELS["qa_defect_density"][0], min_value=float(NUM_LABELS["qa_defect_density"][1]), max_value=float(NUM_LABELS["qa_defect_density"][2]), step=float(NUM_LABELS["qa_defect_density"][3]), value=float(nums["qa_defect_density"]))
        bill = r2c4.number_input(label=NUM_LABELS["billable_hours_ratio"][0], min_value=float(NUM_LABELS["billable_hours_ratio"][1]), max_value=float(NUM_LABELS["billable_hours_ratio"][2]), step=float(NUM_LABELS["billable_hours_ratio"][3]), value=float(nums["billable_hours_ratio"]))

        st.markdown("##### 📚 Engagement & wellbeing")
        g1c1, g1c2, g1c3, g1c4 = st.columns(4)
        train_h = g1c1.number_input(label=NUM_LABELS["training_hours"][0], min_value=float(NUM_LABELS["training_hours"][1]), max_value=float(NUM_LABELS["training_hours"][2]), step=float(NUM_LABELS["training_hours"][3]), value=float(nums["training_hours"]))
        certs = g1c2.number_input(label=NUM_LABELS["certifications_count"][0], min_value=float(NUM_LABELS["certifications_count"][1]), max_value=float(NUM_LABELS["certifications_count"][2]), step=float(NUM_LABELS["certifications_count"][3]), value=float(nums["certifications_count"]))
        hacks = g1c3.number_input(label=NUM_LABELS["internal_hackathons_participated"][0], min_value=float(NUM_LABELS["internal_hackathons_participated"][1]), max_value=float(NUM_LABELS["internal_hackathons_participated"][2]), step=float(NUM_LABELS["internal_hackathons_participated"][3]), value=float(nums["internal_hackathons_participated"]))
        sick = g1c4.number_input(label=NUM_LABELS["sick_days"][0], min_value=float(NUM_LABELS["sick_days"][1]), max_value=float(NUM_LABELS["sick_days"][2]), step=float(NUM_LABELS["sick_days"][3]), value=float(nums["sick_days"]))
        g2c1, g2c2, g2c3 = st.columns(3)
        unpl = g2c1.number_input(label=NUM_LABELS["unplanned_absences"][0], min_value=float(NUM_LABELS["unplanned_absences"][1]), max_value=float(NUM_LABELS["unplanned_absences"][2]), step=float(NUM_LABELS["unplanned_absences"][3]), value=float(nums["unplanned_absences"]))
        login = g2c2.number_input(label=NUM_LABELS["avg_login_hours"][0], min_value=float(NUM_LABELS["avg_login_hours"][1]), max_value=float(NUM_LABELS["avg_login_hours"][2]), step=float(NUM_LABELS["avg_login_hours"][3]), value=float(nums["avg_login_hours"]))
        kudos = g2c3.number_input(label=NUM_LABELS["kudos_count"][0], min_value=float(NUM_LABELS["kudos_count"][1]), max_value=float(NUM_LABELS["kudos_count"][2]), step=float(NUM_LABELS["kudos_count"][3]), value=float(nums["kudos_count"]))

        st.markdown("##### 💬 Feedback & history")
        h1c1, h1c2, h1c3 = st.columns(3)
        peer = h1c1.number_input(label=NUM_LABELS["peer_feedback_score"][0], min_value=float(NUM_LABELS["peer_feedback_score"][1]), max_value=float(NUM_LABELS["peer_feedback_score"][2]), step=float(NUM_LABELS["peer_feedback_score"][3]), value=float(nums["peer_feedback_score"]))
        mgr = h1c2.number_input(label=NUM_LABELS["manager_score_prev"][0], min_value=float(NUM_LABELS["manager_score_prev"][1]), max_value=float(NUM_LABELS["manager_score_prev"][2]), step=float(NUM_LABELS["manager_score_prev"][3]), value=float(nums["manager_score_prev"]))
        promos = h1c3.number_input(label=NUM_LABELS["promotions_in_2y"][0], min_value=float(NUM_LABELS["promotions_in_2y"][1]), max_value=float(NUM_LABELS["promotions_in_2y"][2]), step=float(NUM_LABELS["promotions_in_2y"][3]), value=float(nums["promotions_in_2y"]))

        submitted = st.form_submit_button("🔮 Predict performance band",
                                          type="primary", use_container_width=True)

    if not submitted:
        st.info("Adjust the indicators above and press **Predict performance band**. "
                "Defaults are population medians / modes.")
        return

    payload = {
        "age": age, "education": edu, "department": dept, "job_level": lvl,
        "experience_years": exp, "manager_tenure_years": mgr_ten,
        "projects_count": projects, "avg_task_delay_days": delay,
        "on_time_delivery_rate": otd, "bug_count": bugs,
        "code_review_score": crs, "qa_defect_density": qad,
        "story_points_completed": sp, "billable_hours_ratio": bill,
        "training_hours": train_h, "certifications_count": certs,
        "internal_hackathons_participated": hacks, "sick_days": sick,
        "unplanned_absences": unpl, "avg_login_hours": login,
        "peer_feedback_score": peer, "manager_score_prev": mgr,
        "kudos_count": kudos, "promotions_in_2y": promos,
        "salary_percentile_band": salary,
    }

    from src.prediction import predict_employee
    model = load_model()
    result = predict_employee(model, payload)

    if not result["success"]:
        st.error("Please correct the input:")
        for err in result["errors"]:
            st.write(f"- {err}")
        return

    band = result["predicted_band"]
    probs = result["probabilities"]
    st.session_state["last_prediction"] = {"payload": payload, "result": result}

    st.success(f"### Predicted performance band: {band}")
    b1, b2 = st.columns([2, 3])
    with b1:
        st.markdown("#### Class probabilities")
        prob_df = pd.DataFrame({"Band": list(probs.keys()),
                                "Probability": list(probs.values())})
        fig = px.bar(prob_df, x="Probability", y="Band", orientation="h",
                     color="Band", color_discrete_map=BAND_COLORS,
                     range_x=[0, 1], text="Probability")
        fig.update_layout(height=300, showlegend=False, margin=dict(t=20, b=10))
        st.plotly_chart(fig, use_container_width=True)
    with b2:
        st.markdown("#### What drives this prediction")
        local = result["local_explanation"]
        if local.get("up_drivers"):
            st.markdown("**Pushing the score up ↑**")
            for d in local["up_drivers"][:3]:
                st.write(f"- **{d['feature']}** (value {d['base_value']:.2f}) "
                         f"→ +{d['delta_probability']:.3f} probability")
        if local.get("down_drivers"):
            st.markdown("**Holding the score down ↓**")
            for d in local["down_drivers"][:3]:
                st.write(f"- **{d['feature']}** (value {d['base_value']:.2f}) "
                         f"→ {d['delta_probability']:.3f} probability")
        if not local.get("up_drivers") and not local.get("down_drivers"):
            st.write("No single numeric feature strongly shifts this prediction "
                     "under perturbation — the decision is spread across signals.")
        st.caption("Method: each numeric feature is shifted by one training-set "
                   "standard deviation and the probability change is measured. "
                   "This describes model behaviour locally — not causation.")

    st.markdown("#### 🌱 Supportive development suggestions")
    recs = result["recommendations"]
    if recs:
        for rec in recs:
            st.markdown(
                f'<div class="epp-card"><h4>{rec["title"]}</h4>'
                f'<p><b>Why:</b> {rec["reason"]}</p>'
                f'<p><b>Suggested action:</b> {rec["action"]}</p></div>',
                unsafe_allow_html=True)
    else:
        st.write("No rule thresholds are triggered for this profile — keep up the "
                 "good work and continue regular check-ins.")
    note("Suggestions are generated by transparent rules and are <b>reviewable by a "
         "human</b>. They are never automatic disciplinary, promotion, salary or "
         "termination decisions.")

    report_text = {
        "predicted_band": band, "probabilities": probs,
        "recommendations": recs,
    }
    st.download_button("⬇️ Download prediction summary (JSON)",
                       json.dumps(report_text, indent=2, default=str),
                       "prediction_summary.json", "application/json")


# ---------------------------------------------------------------------------
# 8. Explainability
# ---------------------------------------------------------------------------
def render_explain():
    hero("Explainability", "Which signals the model relies on globally — and how "
         "individual predictions are formed.")
    perm = load_perm_importance()
    metrics = load_metrics()

    st.subheader("Global feature importance (permutation)")
    st.caption("Each feature is randomly shuffled on the untouched test set and "
               "the drop in macro-F1 is measured. Larger = the model depends on "
               "that feature more.")
    top = perm.head(15).iloc[::-1]
    fig = px.bar(top, x="importance_mean", y="feature", orientation="h",
                 error_x="importance_std",
                 title="Top 15 features — permutation importance")
    fig.update_layout(height=480, xaxis_title="Mean macro-F1 decrease",
                      margin=dict(t=45, b=10))
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Full importance table"):
        st.dataframe(perm, use_container_width=True, height=320)

    st.subheader("Individual prediction explanation")
    preds = load_test_predictions()
    options = [f"{r.employee_id} · cycle {getattr(r, 'cycle_id', '')} · "
               f"actual {r.actual_band}"
               for r in preds.itertuples()]
    choice = st.selectbox("Pick a test employee", options, index=0)
    idx = options.index(choice)
    row = preds.iloc[idx]

    from src.data_validation import clean_dataset, load_raw_data
    from src.explainability import explain_single_employee
    from src.preprocessing import add_engineered_features, make_xy, split_data

    df = add_engineered_features(clean_dataset(load_raw_data()))
    _, test_df = split_data(df)
    X_test, _ = make_xy(test_df)
    model = load_model()
    emp_mask = (X_test.index == idx)
    x_row = X_test.iloc[idx]
    local = explain_single_employee(model, x_row, X_train=X_test)

    c1, c2 = st.columns(2)
    c1.metric("Predicted band", local["predicted_class"])
    proba_text = " · ".join(f"{k}: {v:.0%}" for k, v in local["probabilities"].items())
    c2.metric("Actual band", str(row["actual_band"]))
    st.caption(f"Probabilities — {proba_text}")

    lcol, rcol = st.columns(2)
    with lcol:
        st.markdown("**Factors pushing the score up ↑**")
        for d in local["local_explanation"].get("up_drivers", [])[:5]:
            st.write(f"- **{d['feature']}** = {d['base_value']:.2f} → "
                     f"+{d['delta_probability']:.3f}")
    with rcol:
        st.markdown("**Factors holding the score down ↓**")
        for d in local["local_explanation"].get("down_drivers", [])[:5]:
            st.write(f"- **{d['feature']}** = {d['base_value']:.2f} → "
                     f"{d['delta_probability']:.3f}")

    note("⚠️ <b>Limitations:</b> feature importance is not causation; correlated "
         "features share credit; importances are specific to this test set; local "
         "perturbations describe model sensitivity around one point, not real-world "
         "counterfactuals.")


# ---------------------------------------------------------------------------
# 9. Fairness analysis
# ---------------------------------------------------------------------------
def render_fairness():
    hero("Fairness Analysis", "Auditing model outcomes across department, job level "
         "and — audit-only — gender.")
    note("Gender is <b>excluded from model inputs</b> and exists only for this audit. "
         "Passing a statistical check does <b>not</b> prove the model is unbiased; "
         "a gap is evidence of a problem, not of its cause.", "warn")

    fair = load_fairness()
    for grouping in fair["grouping"].unique():
        sub = fair[fair["grouping"] == grouping].copy()
        st.subheader(f"Audit by {grouping}")
        c1, c2 = st.columns([2, 3])
        with c1:
            st.dataframe(sub.drop(columns=["grouping"]), use_container_width=True,
                         hide_index=True)
        with c2:
            fig = px.bar(sub, x="group", y="selection_rate_high",
                         color="group", title=f"'High' selection rate by {grouping}")
            fig.add_hline(y=sub["selection_rate_high"].mean(), line_dash="dash",
                          line_color="#e74c3c", annotation_text="overall mean")
            fig.update_layout(height=360, showlegend=False,
                              yaxis_tickformat=".0%", margin=dict(t=45, b=10))
            st.plotly_chart(fig, use_container_width=True)

    st.subheader("Reading this audit")
    st.markdown("""
    - **Selection rate** = share of employees the model predicts as `High`.
      Large gaps between groups deserve investigation before any deployment.
    - **Macro-F1 by group** shows whether prediction quality is evenly spread —
      small groups (e.g. non-binary employees) have noisy estimates; read the
      support column before drawing conclusions.
    - The synthetic data contains a *simulated historical pay-position shift*,
      which the audit can surface — exactly why audits must run on real data too.
    - Mitigation options if gaps are large: retrain without problematic proxies,
      group-aware thresholds, reweighting, or richer label definitions.
    """)


# ---------------------------------------------------------------------------
# 10. Development recommendations
# ---------------------------------------------------------------------------
def render_recommendations():
    hero("Development Recommendations",
         "Transparent, rule-based development suggestions — supportive and always "
         "human-reviewable.")
    note("🚫 This engine never generates disciplinary actions, promotion/salary "
         "decisions, or termination suggestions.", "warn")

    recs = load_recommendations()
    preds = load_test_predictions()
    ids = sorted(preds["employee_id"].unique())
    emp = st.selectbox("Employee", ids, index=0)

    emp_recs = recs[recs["employee_id"] == emp]
    emp_preds = preds[preds["employee_id"] == emp]
    if len(emp_preds):
        row = emp_preds.iloc[0]
        p1, p2, p3 = st.columns(3)
        p1.metric("Predicted band", str(row.get("predicted_random_forest", "—")))
        p2.metric("Actual band", str(row.get("actual_band", "—")))
        p3.metric("Suggestions", f"{len(emp_recs)}")

    if len(emp_recs):
        for rec in emp_recs.itertuples():
            st.markdown(
                f'<div class="epp-card"><h4>#{rec.rank} — {rec.recommendation}</h4>'
                f'<p><b>Why:</b> {rec.reason}</p>'
                f'<p><b>Suggested action:</b> {rec.suggested_action}</p></div>',
                unsafe_allow_html=True)
    else:
        st.info("No rule thresholds are triggered for this employee — continue "
                "regular development check-ins.")

    with st.expander("Batch recommendations (all scored employees)"):
        st.dataframe(recs, use_container_width=True, height=350)
        st.download_button("⬇️ Download recommendations CSV",
                           recs.to_csv(index=False).encode("utf-8"),
                           "recommendations_batch.csv", "text/csv")
        check = safety_check(recs)
        if check["passed"]:
            st.success("Safety check passed — no disciplinary or high-impact "
                       "language detected.")
        else:
            st.error(f"Safety check flagged terms: {check['flagged_terms']}")


# ---------------------------------------------------------------------------
# 11. Reports & exports
# ---------------------------------------------------------------------------
def render_reports():
    hero("Reports & Exports", "Download datasets, metrics, evaluations and audit "
         "reports.")
    st.subheader("📥 One-click exports")

    files = [
        ("Full synthetic dataset (raw CSV)", config.RAW_DATA_PATH),
        ("Cleaned dataset (processed CSV)", config.PROCESSED_DATA_PATH),
        ("Dataset provenance & label methodology (MD)", config.PROVENANCE_PATH),
        ("Model evaluation report (MD)", config.EVALUATION_REPORT_PATH),
        ("Metrics summary (JSON)", config.METRICS_PATH),
        ("Cross-validation results (CSV)", config.CV_RESULTS_PATH),
        ("Test-set predictions (CSV)", config.TEST_PREDICTIONS_PATH),
        ("Permutation importance (CSV)", config.PERM_IMPORTANCE_PATH),
        ("Fairness audit (CSV)", config.FAIRNESS_REPORT_PATH),
        ("Recommendations batch (CSV)", config.RECOMMENDATIONS_PATH),
        ("Data-quality report (JSON)", config.QUALITY_REPORT_PATH),
    ]
    for label, path in files:
        col1, col2 = st.columns([3, 1])
        col1.markdown(f"**{label}**  \n`{path.name}`")
        if path.exists():
            col2.download_button("Download", path.read_bytes(),
                                 file_name=path.name, key=f"dl_{path.name}")
        else:
            col2.write("— not generated —")

    st.subheader("🖼️ Generated charts")
    if config.GRAPHS_DIR.exists():
        pngs = sorted(config.GRAPHS_DIR.glob("*.png"))
        st.caption(f"{len(pngs)} charts available in images/graphs/")
        sel = st.selectbox("Preview chart", [p.name for p in pngs]) if pngs else None
        if sel:
            st.image(str(config.GRAPHS_DIR / sel))


# ---------------------------------------------------------------------------
# 12. Project information
# ---------------------------------------------------------------------------
def render_info():
    hero("Project Information", "Objectives, architecture, methodology, "
         "limitations and credits.")
    st.markdown("""
    ### 🎯 Objective
    Estimate an employee's **upcoming performance band (High / Medium / Low)**
    from historical work, quality, engagement, attendance and feedback signals,
    and surface the drivers behind each estimate so HR and managers can plan
    supportive action.

    ### 🧱 Architecture
    """)
    st.code("""
employee dataset (CSV)
        │
        ▼
┌──────────────────────┐   ┌─────────────────────┐
│ 1. Data generation   │──▶│ 2. Validation &      │
│    (synthetic, seed) │   │    cleaning           │
└──────────────────────┘   └─────────┬───────────┘
                                     ▼
                          ┌─────────────────────┐
                          │ 3. EDA + charts      │
                          └─────────┬───────────┘
                                    ▼
┌──────────────────────┐   ┌─────────────────────┐
│ 6. Explanations +    │◀──│ 4. Preprocessing +   │
│    fairness audit    │   │    model training    │
└─────────┬────────────┘   └─────────┬───────────┘
          ▼                          ▼
┌──────────────────────┐   ┌─────────────────────┐
│ 7. Recommendation    │──▶│ 8. Streamlit app +   │
│    engine (rules)    │   │    reports & exports │
└──────────────────────┘   └─────────────────────┘
    """, language="text")

    st.markdown("""
    ### 🗂️ Synthetic-data methodology
    - 800 simulated employees × 2 review cycles = 1600 rows, fixed seed (13).
    - Labels come from a documented latent-score formula over seven driver
      groups plus per-row noise — so no single feature can trivially reveal the
      band (verified by tests).
    - Realistic missing values, duplicates and out-of-range values are injected
      to exercise the cleaning pipeline.
    - Full details: **data/dataset_provenance.md**.

    ### 🤖 Machine-learning workflow
    1. Group-aware train/test split (employees never cross folds).
    2. Median-impute + RobustScale numerics; one-hot categoricals (pipeline
       fitted on training data only).
    3. Baseline: Logistic Regression (class-balanced).
    4. Candidate: Random Forest with GridSearchCV, stratified group folds,
       macro-F1 selection.
    5. Untouched test-set evaluation + permutation importance + fairness audit.

    ### ⚠️ Limitations (honest disclosure)
    - The dataset is synthetic — metrics demonstrate the workflow, not
      real-world predictive power.
    - Performance estimates are **decision support**, never a substitute for
      professional HR judgement or employee context.
    - No claim is made that the application can accurately predict every
      employee's future performance.
    - Statistical fairness checks narrow the risk of bias but cannot prove its
      absence; human review remains essential.
    - Sensitive attributes (race, religion, etc.) are never collected or used.

    ### 🔮 Future improvements
    - Longitudinal multi-cycle modelling; calibrated probabilities; drift
      monitoring; richer explainability (SHAP); integration with *authorised*
      HR systems; separate attrition-analytics project.

    ### 🛠️ Technology stack
    Python 3.12+ · pandas · NumPy · scikit-learn · matplotlib · seaborn ·
    Plotly · Streamlit · joblib · pytest · Playwright (screenshots)
    """)
    st.markdown("---")
    st.markdown(f"### 👤 Author\n**{config.FOOTER_CREDIT}**")


# ---------------------------------------------------------------------------
# Navigation
# ---------------------------------------------------------------------------
PAGES = {
    "🏠 Overview Dashboard": render_overview,
    "🗂️ Employee Dataset": render_dataset,
    "✅ Data Quality": render_quality,
    "🔍 Exploratory Analysis": render_eda,
    "📊 Performance Distribution": render_distribution,
    "🤖 Model Training & Evaluation": render_model,
    "🎯 Employee Prediction Simulator": render_simulator,
    "🧠 Explainability": render_explain,
    "⚖️ Fairness Analysis": render_fairness,
    "🌱 Development Recommendations": render_recommendations,
    "📤 Reports and Exports": render_reports,
    "ℹ️ Project Information": render_info,
}


def main():
    logo = PROJECT_ROOT / "images" / "logo.svg"
    if logo.exists():
        st.sidebar.image(str(logo), width=150)
    st.sidebar.title("📊 Employee Performance")
    st.sidebar.caption("Predictor using Data Analytics")
    choice = st.sidebar.radio("Navigation", list(PAGES.keys()),
                              label_visibility="collapsed")
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        f"<small>{config.FOOTER_CREDIT}</small>", unsafe_allow_html=True)

    if not artifacts_ready():
        st.error("Artefacts not found. From the project root run:  "
                 "`python main.py all`  then restart this app.")
        return

    PAGES[choice]()


if __name__ == "__main__":
    main()

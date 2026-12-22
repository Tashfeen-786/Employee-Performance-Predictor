# 📊 Employee Performance Predictor using Data Analytics

> A complete, industry-oriented people-analytics application: it analyses
> historical employee work signals and estimates the **upcoming performance
> band (High / Medium / Low)**, explains the drivers behind every estimate, runs
> fairness audits, and generates **supportive, human-reviewable** development
> recommendations — all behind a professional Streamlit dashboard.

**Developed by Mohammad Tashfeen**

---

## 🎯 Problem statement

Companies spend significant effort each appraisal cycle deciding where to focus
coaching, training and management attention. Decisions made on gut feeling are
slow and inconsistent. This project demonstrates how **responsible data science**
can help: estimate next-cycle performance bands from work, quality, engagement,
attendance and feedback signals — as *decision support*, never as an automated
judgement.

## 🌍 Industry relevance

People analytics powers hiring, appraisal calibration, retention and L&D at
firms like Google, IBM, TCS and Accenture. This project demonstrates the full
stack of skills those teams look for: data engineering → EDA → ML →
explainability → fairness → deployment — with responsible-AI guardrails
throughout.

## ✨ Key features

| # | Feature | Where |
|---|---|---|
| 1 | Reproducible synthetic HR dataset (800 employees × 2 cycles, fixed seed) | `src/data_generation.py` |
| 2 | Automated data-quality validation & cleaning | `src/data_validation.py` |
| 3 | Group-aware (employee-level) leakage-safe train/test splitting | `src/preprocessing.py` |
| 4 | 15 professional EDA charts | `src/eda.py`, `images/graphs/` |
| 5 | Logistic Regression baseline + tuned Random Forest (GridSearchCV, macro-F1) | `src/model_training.py` |
| 6 | Permutation feature importance + local prediction explanations | `src/explainability.py` |
| 7 | Fairness audit across department / job level / gender (audit-only) | `src/fairness.py` |
| 8 | Rule-based development recommendation engine (supportive only) | `src/recommendations.py` |
| 9 | 12-section interactive Streamlit dashboard | `app/streamlit_app.py` |
| 10 | CSV/JSON/Markdown exports, batch scoring, prediction simulator | Dashboard + `main.py` |
| 11 | 57 automated tests incl. live dashboard startup check | `tests/` |
| 12 | Genuine app screenshots via Playwright automation | `images/screenshots/` |

## 🛠️ Technology stack

**Python 3.12+** · pandas · NumPy · scikit-learn · matplotlib · seaborn ·
Plotly · Streamlit · joblib · pytest · Playwright

*No GPU, no paid services, no cloud dependency — everything runs locally.*

## 🏗️ Architecture

```
employee dataset (CSV, synthetic)
        │
        ▼
┌────────────────────┐    ┌──────────────────────┐
│ 1. Data generation │───▶│ 2. Validation and    │
│    (seed = 13)     │    │    cleaning           │
└────────────────────┘    └──────────┬───────────┘
                                     ▼
                          ┌──────────────────────┐
                          │ 3. EDA (15 charts)    │
                          └──────────┬───────────┘
                                     ▼
┌────────────────────┐    ┌──────────────────────┐
│ 6. Explainability  │◀───│ 4. Preprocessing +    │
│    + fairness audit│    │    model training    │
└─────────┬──────────┘    └──────────┬───────────┘
          ▼                          ▼
┌────────────────────┐    ┌──────────────────────┐
│ 7. Recommendation  │───▶│ 8. Streamlit app +    │
│    engine (rules)  │    │    reports & exports │
└────────────────────┘    └──────────────────────┘
```

## 📁 Project structure

```
Employee-Performance-Predictor/
├── app/                     # Streamlit dashboard (12 sections)
│   └── streamlit_app.py
├── src/                     # All pipeline logic (importable modules)
│   ├── config.py            # single source of truth: paths, seed, schema
│   ├── data_generation.py   # synthetic dataset + documented label formula
│   ├── data_validation.py   # quality checks + cleaning
│   ├── preprocessing.py     # feature engineering + group-aware split
│   ├── eda.py               # chart generation
│   ├── model_training.py    # LR + RF training, evaluation, persistence
│   ├── explainability.py    # permutation importance + local explanations
│   ├── fairness.py          # group fairness audits
│   ├── recommendations.py   # rule-based development suggestions
│   ├── prediction.py        # input validation + scoring service
│   └── utils.py
├── data/
│   ├── raw/employee_data_raw.csv          # with injected quality issues
│   ├── processed/employee_data_clean.csv  # cleaned modelling dataset
│   └── dataset_provenance.md              # exact label-generation method
├── models/                  # joblib artefacts + metadata JSON
├── outputs/                 # metrics, CV results, test predictions, audits
├── reports/                 # evaluation + fairness reports (markdown)
├── images/
│   ├── screenshots/         # 18 genuine Playwright captures
│   └── graphs/              # 21 generated analytical charts
├── notebooks/               # guided walkthrough notebook
├── scripts/
│   └── capture_screenshots.py
├── tests/                   # 57 pytest checks
├── docs/                    # full documentation suite
├── main.py                  # pipeline orchestrator (CLI)
├── requirements.txt
└── README.md
```

## 📦 Dataset

**100% synthetic** — real HR data is confidential. Generated by
`src/data_generation.py` with fixed seed 13:

* **800 simulated employees × 2 review cycles = 1600 rows** (+ injected quality
  issues in the raw file: ~5% missing values, 8 duplicate rows, 13 out-of-range
  values — all detected and cleaned by the pipeline).
* **Target:** `perf_band_next` ∈ {Low, Medium, High}, produced by a **documented
  latent-score formula** over seven driver groups plus per-row noise
  (σ = 0.09) — see `data/dataset_provenance.md` for the exact weights.
* A test proves **no single feature can trivially predict the band**
  (best one-level decision stump < 0.75 accuracy).
* `gender` exists **only** for fairness auditing and is **excluded from model
  inputs**; a small simulated legacy pay-position shift lets the audit
  demonstrate a realistic disparity to detect.

## 🤖 Machine-learning workflow

1. **Split:** StratifiedGroupKFold — all rows of one employee stay in one fold
   (test = 20% of employees: 322 rows / 161 employees).
2. **Preprocess (pipeline-fitted on training data only):** median imputation +
   RobustScaler (numeric), most-frequent imputation + OneHotEncoder
   (categorical). Identifiers, audit-only and leakage columns excluded.
3. **Baseline:** Logistic Regression (`class_weight='balanced'`).
4. **Candidate:** Random Forest + GridSearchCV over
   `n_estimators ∈ {200, 400}`, `max_depth ∈ {8, 12, None}`,
   `min_samples_leaf ∈ {1, 3, 5}` with group-aware 5-fold CV, scoring macro-F1.
5. **Evaluation** on the untouched test set + permutation importance + fairness
   audit + rule-based recommendations.

## 📈 Results (actually executed — not illustrative)

| Metric | Logistic Regression (baseline) | **Random Forest (tuned)** |
|---|---|---|
| Accuracy | 0.711 | **0.752** |
| Macro precision | 0.696 | **0.742** |
| Macro recall | 0.764 | 0.731 |
| **Macro F1** | 0.713 | **0.736** |
| CV macro-F1 (5-fold, group-aware) | 0.709 ± 0.020 | **0.724 ± 0.023** |

Best Random Forest parameters: `max_depth=12, min_samples_leaf=3, n_estimators=200`

Per-class performance (Random Forest):

| Band | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Low | 0.708 | 0.708 | 0.708 | 65 |
| Medium | 0.768 | 0.793 | 0.780 | 179 |
| High | 0.750 | 0.692 | 0.720 | 78 |

Confusion matrix (Random Forest):

```
        Low  Medium  High
Low      46      19     0
Medium   19     142    18
High      0      24    54
```

Honest reading: confusion occurs **only between adjacent bands** (Low↔Medium,
Medium↔High) — never Low↔High. Medium is the widest band and absorbs most
errors, as expected. Top model drivers (permutation importance on the test
set): `on_time_delivery_rate`, `delivery_quality_index`, `bug_count`,
`qa_defect_density`, `feedback_composite`. Full report: `reports/evaluation_report.md`.

## 🧪 Testing

```bash
python -m pytest tests/ -q
```

**57 tests passed** covering: dataset generation & reproducibility, label
non-triviality, validation, cleaning, leakage-safe splitting, preprocessing,
training, persistence, prediction & input validation, recommendation safety
(no disciplinary language), fairness maths, exports, and a **live dashboard
startup check** (boots Streamlit and polls its health endpoint).

## 📸 Application screenshots (genuine — Playwright-captured)

| | |
|---|---|
| ![Dashboard](images/screenshots/01_main_dashboard.png) | ![Dataset](images/screenshots/02_dataset_preview.png) |
| *Main dashboard* | *Dataset preview* |
| ![Quality](images/screenshots/03_data_quality_analysis.png) | ![Dept](images/screenshots/05_department_comparison.png) |
| *Data-quality analysis* | *Department comparison* |
| ![Model](images/screenshots/07_model_evaluation.png) | ![CM](images/screenshots/08_confusion_matrix.png) |
| *Model evaluation* | *Confusion matrices* |
| ![Importance](images/screenshots/09_feature_importance.png) | ![Simulator](images/screenshots/11_prediction_simulator.png) |
| *Feature importance* | *Prediction simulator* |
| ![Results](images/screenshots/12_prediction_results.png) | ![Recs](images/screenshots/13_recommendation_results.png) |
| *Prediction results* | *Recommendation results* |
| ![Fairness](images/screenshots/15_fairness_analysis.png) | ![Final](images/screenshots/18_final_application_interface.png) |
| *Fairness analysis* | *Final application interface* |

## 🚀 Installation & running (Windows PowerShell / macOS / Linux)

```powershell
# 1. Clone / unzip, then open a terminal in the project folder
cd Employee-Performance-Predictor

# 2. Create and activate a virtual environment (Python 3.12 recommended)
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1        # macOS/Linux: source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the FULL pipeline (data -> validation -> EDA -> train -> explain
#    -> fairness -> reports). Takes ~2 minutes.
python main.py all

# 5. Launch the dashboard
streamlit run app/streamlit_app.py
# -> open http://localhost:8501
```

Individual steps: `python main.py data | validate | eda | train | explain | fairness | reports`
Tests: `python -m pytest tests/ -q`
Screenshots (needs `python -m playwright install chromium` once):
`python scripts/capture_screenshots.py`

## ☁️ Deploy on Render (Free)

The included Streamlit dashboard can be hosted on Render's **Free** web-service plan.

- **Root Directory:** repository root (`.`)
- **Runtime:** Python 3.12.8 (pinned in `.python-version`)
- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `streamlit run app/streamlit_app.py --server.address 0.0.0.0 --server.port $PORT --server.headless true`
- **Health Check Path:** `/_stcore/health`
- **Region:** Singapore
- **Plan:** Free

Connect this GitHub repository to Render, select the `main` branch, and use the
settings above. Keep automatic deployment enabled to publish future commits.
The Free plan may spin down after inactivity, so the first visit after a quiet
period can take longer to start.

---

## ⚠️ Limitations (honest disclosure)

* The dataset is **synthetic** — metrics demonstrate the workflow, **not**
  real-world predictive power, and no claim is made that the application can
  accurately predict every employee's future performance.
* Model output is **decision support only** — it never replaces professional HR
  judgement and must not drive automated high-impact employment decisions.
* Statistical fairness checks narrow bias risk but **cannot prove a model is
  unbiased**; human review stays essential.
* Feature importance ≠ causation; correlated features share credit.
* The recommendation engine offers supportive suggestions only — never
  disciplinary, promotion, salary or termination decisions.

## 🔮 Future improvements

Longitudinal multi-cycle modelling, probability calibration, data-drift
monitoring, SHAP-based explanations, richer fairness mitigation (group-aware
thresholds, reweighting), integration with *authorised* HR systems, and a
separate employee-attrition analytics project. See `docs/future_improvements.md`.

## 📚 Documentation

| Document | Contents |
|---|---|
| `docs/technical_documentation.md` | module-by-module technical reference |
| `docs/beginner_guide.md` | plain-English explanation for newcomers |
| `docs/manual_workflow.md` | step-by-step manual execution guide |
| `docs/virtual_simulation.md` | how the synthetic company is simulated |
| `docs/installation.md` | detailed setup incl. Windows PowerShell |
| `docs/troubleshooting.md` | common errors and fixes |
| `docs/github_guide.md` | repo setup, topics, commit messages |
| `docs/interview_preparation.md` | 15 interview Q&A + HR/tech pitches |
| `docs/career_material.md` | resume bullet points + LinkedIn draft |
| `docs/future_improvements.md` | roadmap |

## 📄 License

MIT — see [LICENSE](LICENSE).

---

**Developed by Mohammad Tashfeen**

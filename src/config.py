"""
Central configuration for the Employee Performance Predictor project.

All paths, seeds, feature lists and validation rules live here so that every
module (data generation, validation, training, app, tests) agrees on one source
of truth.

Developed by Mohammad Tashfeen
"""
import os
from pathlib import Path

# Keep matplotlib's cache in a writable temp location (avoids sandbox issues)
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-cache")

# ---------------------------------------------------------------------------
# Project identity
# ---------------------------------------------------------------------------
PROJECT_NAME = "Employee Performance Predictor using Data Analytics"
FOOTER_CREDIT = "Developed by Mohammad Tashfeen"

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 13                       # matches the reference PDF's random_state=13
TEST_SIZE = 0.2                 # 20% of employees held out for final evaluation
CV_SPLITS = 5                   # stratified group-aware cross-validation folds

# ---------------------------------------------------------------------------
# Paths (everything is resolved relative to the project root)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "employee_data_raw.csv"
PROCESSED_DATA_PATH = DATA_DIR / "processed" / "employee_data_clean.csv"
PROVENANCE_PATH = DATA_DIR / "dataset_provenance.md"

MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "employee_perf_model.pkl"
BASELINE_MODEL_PATH = MODELS_DIR / "employee_perf_baseline_logreg.pkl"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"

OUTPUTS_DIR = ROOT / "outputs"
REPORTS_DIR = ROOT / "reports"
IMAGES_DIR = ROOT / "images"
GRAPHS_DIR = IMAGES_DIR / "graphs"
SCREENSHOTS_DIR = IMAGES_DIR / "screenshots"

# Key artefact files
METRICS_PATH = OUTPUTS_DIR / "metrics.json"
CV_RESULTS_PATH = OUTPUTS_DIR / "cv_results.csv"
TEST_PREDICTIONS_PATH = OUTPUTS_DIR / "test_predictions.csv"
QUALITY_REPORT_PATH = OUTPUTS_DIR / "data_quality_report.json"
FAIRNESS_REPORT_PATH = OUTPUTS_DIR / "fairness_report.csv"
PERM_IMPORTANCE_PATH = OUTPUTS_DIR / "permutation_importance.csv"
RECOMMENDATIONS_PATH = OUTPUTS_DIR / "recommendations_batch.csv"
EVALUATION_REPORT_PATH = REPORTS_DIR / "evaluation_report.md"

# ---------------------------------------------------------------------------
# Dataset schema
# ---------------------------------------------------------------------------
TARGET = "perf_band_next"
CLASS_ORDER = ["Low", "Medium", "High"]

# Identifier / audit-only columns.  `gender` is NEVER used as a model input;
# it exists solely for the fairness audit (see docs/technical_documentation.md).
# `label_latent_score` is the simulated true score used to create the label and
# is excluded from modelling to prevent target leakage.
EXCLUDE_FROM_MODEL = ["employee_id", "cycle_id", "gender", "label_latent_score", TARGET]

IDENTITY_COLS = ["employee_id", "cycle_id"]
AUDIT_ONLY_COLS = ["gender"]
LEAKAGE_COLS = ["label_latent_score"]

CATEGORICAL_COLS = ["education", "department", "job_level"]
NUMERIC_COLS = [
    "age", "experience_years", "manager_tenure_years",
    "projects_count", "avg_task_delay_days", "on_time_delivery_rate",
    "bug_count", "code_review_score", "qa_defect_density",
    "story_points_completed", "billable_hours_ratio",
    "training_hours", "certifications_count", "internal_hackathons_participated",
    "sick_days", "unplanned_absences", "avg_login_hours",
    "peer_feedback_score", "manager_score_prev", "kudos_count",
    "promotions_in_2y", "salary_percentile_band",
]

# ---------------------------------------------------------------------------
# Data-quality validation rules  (column -> (min, max)) — mirrors the rules in
# the project specification (Step 2 of the reference PDF).
# ---------------------------------------------------------------------------
VALIDATION_RULES = {
    "age": (18, 65),
    "experience_years": (0, 45),
    "manager_tenure_years": (0, 40),
    "projects_count": (0, 40),
    "avg_task_delay_days": (-10, 60),
    "on_time_delivery_rate": (0.0, 1.0),
    "bug_count": (0, 100),
    "code_review_score": (0.0, 5.0),
    "qa_defect_density": (0.0, 1.0),
    "story_points_completed": (0, 250),
    "billable_hours_ratio": (0.0, 1.0),
    "training_hours": (0, 240),
    "certifications_count": (0, 20),
    "internal_hackathons_participated": (0, 15),
    "sick_days": (0, 60),
    "unplanned_absences": (0, 40),
    "avg_login_hours": (3.0, 16.0),
    "peer_feedback_score": (0.0, 5.0),
    "manager_score_prev": (0.0, 5.0),
    "kudos_count": (0, 50),
    "promotions_in_2y": (0, 2),
    "salary_percentile_band": (0.0, 1.0),
}

ALLOWED_CATEGORIES = {
    "education": ["Bachelors", "Masters", "PhD"],
    "department": [
        "Engineering", "Sales", "Marketing", "Human Resources",
        "Finance", "Operations", "Customer Support",
    ],
    "job_level": ["L1", "L2", "L3", "L4", "L5"],
    "gender": ["Female", "Male", "Non-binary"],          # audit only
    TARGET: CLASS_ORDER,
}

# ---------------------------------------------------------------------------
# Dataset generation parameters
# ---------------------------------------------------------------------------
N_EMPLOYEES = 800          # unique employees
N_CYCLES = 2               # performance-review cycles per employee
N_ROWS = N_EMPLOYEES * N_CYCLES   # 1600 raw rows before issue injection

# Class-share targets used when cutting the simulated latent score
LOW_SHARE = 0.20
HIGH_SHARE = 0.22


def ensure_directories() -> None:
    """Create every output directory the project relies on."""
    for path in (DATA_DIR, DATA_DIR / "raw", DATA_DIR / "processed",
                 MODELS_DIR, OUTPUTS_DIR, REPORTS_DIR, IMAGES_DIR,
                 GRAPHS_DIR, SCREENSHOTS_DIR):
        path.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    ensure_directories()
    print(f"Project root : {ROOT}")
    print(f"Raw data     : {RAW_DATA_PATH}")
    print(f"Model        : {MODEL_PATH}")
    print(FOOTER_CREDIT)

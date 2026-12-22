"""
Prediction service: input validation, model loading, single/batch prediction
with explanations and recommendations.

Developed by Mohammad Tashfeen
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd

from src import config
from src.explainability import explain_single_employee
from src.preprocessing import add_engineered_features
from src.recommendations import generate_recommendations

# Fields the simulator form must provide (raw schema)
REQUIRED_FIELDS = [
    "age", "education", "department", "job_level", "experience_years",
    "manager_tenure_years", "projects_count", "avg_task_delay_days",
    "on_time_delivery_rate", "bug_count", "code_review_score",
    "qa_defect_density", "story_points_completed", "billable_hours_ratio",
    "training_hours", "certifications_count", "internal_hackathons_participated",
    "sick_days", "unplanned_absences", "avg_login_hours",
    "peer_feedback_score", "manager_score_prev", "kudos_count",
    "promotions_in_2y", "salary_percentile_band",
]


def load_model(path=None):
    """Load the trained pipeline artefact."""
    path = path or config.MODEL_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Model artefact not found at {path}. "
            "Run `python main.py train` first.")
    return joblib.load(path)


def validate_input(payload: Dict) -> Tuple[bool, List[str]]:
    """Validate one prediction payload. Returns (ok, error_messages)."""
    errors: List[str] = []
    for field in REQUIRED_FIELDS:
        if field not in payload or payload[field] is None:
            errors.append(f"Missing required field: {field}")
    if errors:
        return False, errors

    for col, (lo, hi) in config.VALIDATION_RULES.items():
        if col not in payload:
            continue
        try:
            v = float(payload[col])
        except (TypeError, ValueError):
            errors.append(f"{col}: must be numeric (got {payload[col]!r})")
            continue
        if not (lo <= v <= hi):
            errors.append(f"{col}: {v} outside the allowed range [{lo}, {hi}]")

    for col, allowed in config.ALLOWED_CATEGORIES.items():
        if col in (config.TARGET, "gender"):
            continue
        if col in payload and str(payload[col]) not in allowed:
            errors.append(f"{col}: must be one of {allowed} (got {payload[col]!r})")
    return len(errors) == 0, errors


def predict_employee(model, payload: Dict, X_train: pd.DataFrame = None) -> Dict:
    """
    Full single-employee scoring:
    band + probabilities + local explanation + supportive recommendations.
    """
    ok, errors = validate_input(payload)
    if not ok:
        return {"success": False, "errors": errors}

    row_df = pd.DataFrame([payload])
    row_df = add_engineered_features(row_df)
    # keep only the columns the model expects (fill extras / missing gracefully)
    model_features = [c for c in row_df.columns if c not in config.EXCLUDE_FROM_MODEL]
    row_df = row_df[model_features]

    proba = model.predict_proba(row_df)[0]
    classes = list(model.classes_)
    band = classes[int(np.argmax(proba))]

    # local explanation (perturbation sensitivity on numeric inputs)
    numeric_cols = [c for c in row_df.columns
                    if pd.api.types.is_numeric_dtype(row_df[c])]
    local = explain_single_employee(model, row_df.iloc[0], X_train=X_train)

    payload_with_band = dict(payload)
    payload_with_band["predicted_band"] = band
    recs = generate_recommendations(payload_with_band)

    return {
        "success": True,
        "predicted_band": band,
        "probabilities": {c: round(float(p), 4) for c, p in zip(classes, proba)},
        "local_explanation": local["local_explanation"],
        "recommendations": recs,
    }


def predict_batch(model, df: pd.DataFrame) -> pd.DataFrame:
    """Score a dataframe (already cleaned); returns bands + probabilities."""
    df_eng = add_engineered_features(df)
    feature_cols = [c for c in df_eng.columns if c not in config.EXCLUDE_FROM_MODEL]
    X = df_eng[feature_cols]
    proba = model.predict_proba(X)
    classes = list(model.classes_)
    out = df[["employee_id"]].copy() if "employee_id" in df.columns else pd.DataFrame(index=df.index)
    out["predicted_band"] = model.predict(X)
    for i, cls in enumerate(classes):
        out[f"proba_{cls}"] = proba[:, i].round(4)
    return out

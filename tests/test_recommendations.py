"""Tests for the rule-based recommendation engine (incl. safety guardrails)."""
import pandas as pd

from src.recommendations import (FORBIDDEN_TERMS, generate_batch_recommendations,
                                 generate_recommendations, safety_check)


BASE_ROW = {
    "employee_id": "E9001", "cycle_id": 0,
    "on_time_delivery_rate": 0.55, "avg_task_delay_days": 14,
    "bug_count": 9, "qa_defect_density": 0.30, "code_review_score": 2.4,
    "training_hours": 6, "certifications_count": 0, "projects_count": 1,
    "unplanned_absences": 7, "manager_score_prev": 2.4,
    "peer_feedback_score": 2.6, "story_points_completed": 8,
    "billable_hours_ratio": 0.45, "predicted_band": "Low",
}


def test_weak_employee_gets_recommendations_with_reasons():
    recs = generate_recommendations(BASE_ROW)
    assert len(recs) >= 3
    for rec in recs:
        assert rec["reason"], "every recommendation must carry a reason"
        assert rec["action"]
        assert rec["title"]


def test_max_items_respected():
    recs = generate_recommendations(BASE_ROW, max_items=2)
    assert len(recs) == 2


def test_strong_employee_gets_recognition():
    strong = dict(BASE_ROW, on_time_delivery_rate=0.95, avg_task_delay_days=1,
                  bug_count=1, qa_defect_density=0.02, code_review_score=4.7,
                  training_hours=60, certifications_count=3, projects_count=6,
                  unplanned_absences=0, manager_score_prev=4.6,
                  peer_feedback_score=4.5, story_points_completed=40,
                  billable_hours_ratio=0.9, predicted_band="High")
    recs = generate_recommendations(strong)
    ids = [r["rule_id"] for r in recs]
    assert "recognition_high_performer" in ids


def test_no_disciplinary_language():
    recs = generate_batch_recommendations(pd.DataFrame([BASE_ROW]))
    check = safety_check(recs)
    assert check["passed"], f"forbidden terms found: {check['flagged_terms']}"


def test_forbidden_terms_list_is_enforced():
    evil = pd.DataFrame([{"recommendation": "Terminate the employee immediately"}])
    check = safety_check(evil)
    assert not check["passed"]


def test_batch_recommendations_shape(small_clean_df):
    df = small_clean_df.dropna(subset=["perf_band_next"]).head(30)
    recs = generate_batch_recommendations(df)
    assert set(["employee_id", "rank", "recommendation", "reason",
                "suggested_action"]) <= set(recs.columns)
    if len(recs):
        assert recs["reason"].str.len().min() > 10


def test_rules_cover_required_areas():
    from src.recommendations import RULES
    ids = {r[0] for r in RULES}
    for expected in ["low_ontime_delivery", "high_task_delay", "quality_issues",
                     "low_training", "limited_project_exposure"]:
        assert expected in ids

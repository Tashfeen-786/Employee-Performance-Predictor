"""Tests for model training, evaluation and persistence."""
import json

import joblib
import numpy as np
import pytest

from src import config
from src.model_training import compute_metrics


def test_training_produces_full_metrics(quick_training):
    metrics = quick_training["metrics"]
    for model_name in ["Logistic Regression (baseline)", "Random Forest (tuned)"]:
        m = metrics[model_name]
        for key in ["accuracy", "macro_precision", "macro_recall", "macro_f1",
                    "per_class", "classification_report_text", "confusion_matrix"]:
            assert key in m, f"{model_name} missing {key}"
        assert 0 <= m["accuracy"] <= 1
        assert 0 <= m["macro_f1"] <= 1
        for band in config.CLASS_ORDER:
            assert band in m["per_class"]


def test_confusion_matrix_shape_and_totals(quick_training):
    for m in quick_training["metrics"].values():
        cm = np.array(m["confusion_matrix"])
        assert cm.shape == (3, 3)
        assert cm.sum() == quick_training["n_test_rows"]


def test_model_beats_chance(quick_training):
    """The tuned RF must beat a naive chance-level macro-F1 on real signal."""
    f1 = quick_training["metrics"]["Random Forest (tuned)"]["macro_f1"]
    assert f1 > 0.35, f"macro-F1 {f1} is barely better than chance"


def test_group_aware_split_sizes(quick_training):
    assert quick_training["n_train_rows"] + quick_training["n_test_rows"] == 180
    assert quick_training["n_train_employees"] + quick_training["n_test_employees"] == 90


def test_model_persistence_roundtrip(quick_training, tmp_path, sample_payload):
    model = quick_training["models"][quick_training["best_model_name"]]
    path = tmp_path / "model.pkl"
    joblib.dump(model, path)
    loaded = joblib.load(path)
    import pandas as pd
    from src.preprocessing import add_engineered_features
    row = pd.DataFrame([sample_payload])
    row = add_engineered_features(row)
    feats = [c for c in row.columns if c not in config.EXCLUDE_FROM_MODEL]
    pred_a = model.predict(row[feats])
    pred_b = loaded.predict(row[feats])
    assert pred_a == pred_b


def test_metrics_json_serialisable(quick_training):
    text = json.dumps({k: v for k, v in quick_training["metrics"].items()})
    assert "macro_f1" in text


def test_compute_metrics_perfect_predictions():
    import pandas as pd
    y = pd.Series(["Low", "Medium", "High", "High"])
    m = compute_metrics(y, y.copy())
    assert m["accuracy"] == 1.0
    assert m["macro_f1"] == 1.0
    assert np.array(m["confusion_matrix"]).sum() == 4


def test_saved_artifacts_loadable():
    """If the real artefacts exist on disk, they must load and score."""
    if not config.MODEL_PATH.exists():
        pytest.skip("full model artefacts not generated yet")
    model = joblib.load(config.MODEL_PATH)
    assert hasattr(model, "predict_proba")
    assert config.METRICS_PATH.exists()
    meta = json.loads(config.MODEL_METADATA_PATH.read_text())
    assert "best_params" in meta and "test_macro_f1" in meta

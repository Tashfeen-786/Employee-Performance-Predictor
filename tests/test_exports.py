"""Tests for export helpers and end-to-end artefact creation."""
import json

import pandas as pd

from src import config
from src.data_validation import quality_report_frame, validate_dataset
from src.recommendations import generate_batch_recommendations


def test_quality_report_exportable(small_raw_df, tmp_path):
    report = validate_dataset(small_raw_df)
    frame = quality_report_frame(report)
    path = tmp_path / "quality.csv"
    frame.to_csv(path, index=False)
    assert path.exists() and path.stat().st_size > 0
    (tmp_path / "quality.json").write_text(json.dumps(report, default=str))
    assert json.loads((tmp_path / "quality.json").read_text())["n_rows"] > 0


def test_recommendations_exportable(small_clean_df, tmp_path):
    recs = generate_batch_recommendations(small_clean_df.head(10))
    path = tmp_path / "recs.csv"
    recs.to_csv(path, index=False)
    assert path.exists()


def test_pipeline_artefacts_exist():
    """After `python main.py all`, every documented artefact must exist."""
    required = [
        config.RAW_DATA_PATH, config.PROCESSED_DATA_PATH,
        config.PROVENANCE_PATH, config.QUALITY_REPORT_PATH,
    ]
    missing = [str(p) for p in required if not p.exists()]
    assert not missing, f"missing artefacts: {missing}"


def test_graphs_generated():
    if not config.GRAPHS_DIR.exists():
        return
    pngs = list(config.GRAPHS_DIR.glob("*.png"))
    assert len(pngs) >= 10, f"expected >=10 charts, found {len(pngs)}"


def test_dataset_provenance_mentions_synthetic():
    if not config.PROVENANCE_PATH.exists():
        return
    text = config.PROVENANCE_PATH.read_text()
    assert "SYNTHETIC" in text
    assert "label" in text.lower()

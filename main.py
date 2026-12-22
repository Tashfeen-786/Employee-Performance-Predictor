#!/usr/bin/env python3
"""
Employee Performance Predictor using Data Analytics — pipeline orchestrator.

Usage (from the project root):
    python main.py all          # run the complete pipeline
    python main.py data         # generate synthetic dataset + provenance
    python main.py validate     # data-quality report + clean dataset
    python main.py eda          # generate analytical charts
    python main.py train        # train + evaluate + persist models
    python main.py explain      # permutation importance + local explanations
    python main.py fairness     # fairness audit across groups
    python main.py reports      # batch recommendations + summary reports
    python main.py screenshots  # capture real app screenshots (Playwright)

Developed by Mohammad Tashfeen
"""
from __future__ import annotations

import argparse
import sys

from src import config
from src.utils import Timer, save_text


def step_data():
    from src.data_generation import generate_dataset_files
    generate_dataset_files()


def step_validate():
    from src.data_validation import run_validation_pipeline
    run_validation_pipeline(save=True)


def step_eda():
    from src.data_validation import load_raw_data, validate_dataset, clean_dataset
    from src.data_generation import build_provenance
    from src.eda import generate_all_charts

    df_raw = load_raw_data()
    report = validate_dataset(df_raw)
    df_clean = clean_dataset(df_raw)
    paths = generate_all_charts(df_clean, report)
    # refreshed provenance reflects final row counts
    save_text(build_provenance(df_raw, df_clean), config.PROVENANCE_PATH)
    print(f"EDA charts written: {len(paths)} -> {config.GRAPHS_DIR}")


def step_train():
    from src.model_training import train_and_evaluate
    res = train_and_evaluate()
    print(f"\nBest model     : {res['best_model_name']}")
    print(f"Test macro-F1  : {res['best_macro_f1_test']:.4f}")
    print(f"Artefacts      : {config.MODEL_PATH.name}, {config.METRICS_PATH.name}")


def _load_trained():
    """Load cleaned data + saved model and rebuild the held-out test split."""
    from src.data_validation import load_raw_data, clean_dataset
    from src.prediction import load_model
    from src.preprocessing import add_engineered_features, make_xy, split_data

    df = add_engineered_features(clean_dataset(load_raw_data()))
    train_df, test_df = split_data(df)
    X_test, y_test = make_xy(test_df)
    model = load_model()
    return df, train_df, test_df, X_test, y_test, model


def step_explain():
    from src.explainability import (explain_single_employee,
                                    global_permutation_importance,
                                    plot_permutation_importance)
    from src.utils import save_json

    _, _, _, X_test, y_test, model = _load_trained()

    with Timer("Permutation importance"):
        perm = global_permutation_importance(model, X_test, y_test)
    perm.to_csv(config.PERM_IMPORTANCE_PATH, index=False)
    plot_permutation_importance(perm, config.GRAPHS_DIR / "21_model_feature_importance.png")

    # one worked example of a local explanation
    example = X_test.iloc[[0]]
    local = explain_single_employee(model, example.iloc[0], X_train=X_test)
    save_json(local, config.OUTPUTS_DIR / "local_explanation_example.json")

    print(f"Top 5 drivers:\n{perm.head(5).to_string(index=False)}")
    print(f"Local example -> predicted {local['predicted_class']} "
          f"({local['probabilities']})")


def step_fairness():
    import pandas as pd
    from src.fairness import (audit_report_frame, fairness_summary_text,
                              plot_selection_rates, run_fairness_audit)

    _, _, test_df, X_test, y_test, model = _load_trained()
    y_pred = model.predict(X_test)

    audit = run_fairness_audit(test_df, pd.Series(y_pred))
    report_df = audit_report_frame(audit)
    report_df.to_csv(config.FAIRNESS_REPORT_PATH, index=False)
    plot_selection_rates(audit, config.GRAPHS_DIR / "16_fairness_selection_rates.png")
    save_text(fairness_summary_text(audit), config.REPORTS_DIR / "fairness_report.md")
    print(report_df.to_string(index=False))
    print(f"Saved: {config.FAIRNESS_REPORT_PATH}")


def step_reports():
    import pandas as pd
    from src.data_validation import load_raw_data, clean_dataset
    from src.recommendations import (generate_batch_recommendations,
                                     safety_check)

    df = clean_dataset(load_raw_data())
    if config.TEST_PREDICTIONS_PATH.exists():
        preds = pd.read_csv(config.TEST_PREDICTIONS_PATH)
        key_cols = [c for c in ("employee_id", "cycle_id") if c in preds.columns]
        sample_keys = preds.head(150)[key_cols]
        df_sample = df.merge(sample_keys, on=key_cols, how="inner")
        merged = df_sample.merge(
            preds[key_cols + ["predicted_random_forest"]], on=key_cols, how="left")
        band_list = merged["predicted_random_forest"].tolist()
        recs = generate_batch_recommendations(df_sample, predicted_bands=band_list)
    else:
        recs = generate_batch_recommendations(df.head(150))
    recs.to_csv(config.RECOMMENDATIONS_PATH, index=False)
    check = safety_check(recs)
    print(f"Recommendations: {len(recs)} rows -> {config.RECOMMENDATIONS_PATH}")
    print(f"Safety check passed: {check['passed']} (flagged: {check['flagged_terms']})")


def step_screenshots():
    import subprocess
    script = config.ROOT / "scripts" / "capture_screenshots.py"
    subprocess.run([sys.executable, str(script)], check=False)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Employee Performance Predictor — pipeline orchestrator")
    parser.add_argument("command", nargs="?", default="all",
                        choices=["all", "data", "validate", "eda", "train",
                                 "explain", "fairness", "reports", "screenshots"],
                        help="pipeline step to run")
    args = parser.parse_args(argv)
    config.ensure_directories()

    steps = {
        "data": step_data,
        "validate": step_validate,
        "eda": step_eda,
        "train": step_train,
        "explain": step_explain,
        "fairness": step_fairness,
        "reports": step_reports,
        "screenshots": step_screenshots,
    }

    if args.command == "all":
        for name in ["data", "validate", "eda", "train", "explain",
                     "fairness", "reports"]:
            with Timer(f"STEP: {name}"):
                steps[name]()
        print("\n" + "=" * 78)
        print("Pipeline complete. Next: streamlit run app/streamlit_app.py")
        print("=" * 78)
    else:
        steps[args.command]()


if __name__ == "__main__":
    main()

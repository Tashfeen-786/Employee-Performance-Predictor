"""
Model training and evaluation.

Pipeline
--------
1. Engineer features (transparent, pre-cycle inputs only).
2. Group-aware stratified train/test split (no employee leaks across folds).
3. Baseline: LogisticRegression(class_weight='balanced').
4. Candidate: RandomForestClassifier(class_weight='balanced') with
   GridSearchCV (stratified GROUP-aware folds, scoring = macro-F1).
5. Evaluate both on the untouched test set: accuracy, macro precision /
   recall / F1, per-class report, confusion matrix, CV results.
6. Persist artefacts (joblib + JSON/CSV/markdown reports).

No result is ever hard-coded — every number written to disk is computed here.

Developed by Mohammad Tashfeen
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from src import config
from src.preprocessing import (add_engineered_features, build_preprocessor,
                               get_feature_columns, make_xy, split_data)
from src.utils import save_json, save_text, Timer

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------
def compute_metrics(y_true, y_pred) -> Dict:
    """Compute the full metric suite for a multiclass prediction vector."""
    labels = config.CLASS_ORDER
    report_dict = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    metrics = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "per_class": {
            band: {k: round(float(report_dict[band][k]), 4)
                   for k in ("precision", "recall", "f1-score", "support")}
            for band in labels if band in report_dict},
        "classification_report_text": classification_report(
            y_true, y_pred, digits=3, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "confusion_matrix_labels": labels,
    }
    return metrics


# ---------------------------------------------------------------------------
# Charts for model evaluation
# ---------------------------------------------------------------------------
def plot_confusion_matrix(cm, labels, title: str, out_path: Path) -> str:
    fig, ax = plt.subplots(figsize=(6, 4.8))
    sns.heatmap(np.array(cm), annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Predicted band")
    ax.set_ylabel("Actual band")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    return str(out_path)


def plot_model_comparison(metrics: Dict, out_path: Path) -> str:
    rows = []
    for name, m in metrics.items():
        rows.append({"Model": name,
                     "Accuracy": m["accuracy"],
                     "Macro-Precision": m["macro_precision"],
                     "Macro-Recall": m["macro_recall"],
                     "Macro-F1": m["macro_f1"]})
    df = pd.DataFrame(rows).set_index("Model")
    fig, ax = plt.subplots(figsize=(8, 4.4))
    df.plot(kind="bar", ax=ax, color=["#2c6e9e", "#27ae60", "#e67e22", "#8e44ad"],
            edgecolor="white")
    ax.set_title("Model comparison on the untouched test set")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.xticks(rotation=0)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    return str(out_path)


def plot_cv_comparison(cv_scores: Dict, out_path: Path) -> str:
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    names = list(cv_scores.keys())
    means = [cv_scores[n]["mean"] for n in names]
    stds = [cv_scores[n]["std"] for n in names]
    bars = ax.bar(names, means, yerr=stds, capsize=6,
                  color=["#2c6e9e", "#27ae60"][:len(names)], edgecolor="white")
    ax.bar_label(bars, fmt="%.3f")
    ax.set_ylim(0, 1.05)
    ax.set_title("Cross-validation macro-F1 (mean ± std, group-aware folds)")
    ax.set_ylabel("Macro-F1")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    return str(out_path)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_and_evaluate(df: pd.DataFrame = None, quick: bool = False,
                       save: bool = True) -> Dict:
    """
    Full training + evaluation run.  Returns a results dictionary and (when
    save=True) persists models and reports to disk.
    """
    start = time.perf_counter()
    config.ensure_directories()

    if df is None:
        from src.data_validation import load_raw_data, clean_dataset
        df = clean_dataset(load_raw_data())

    df_eng = add_engineered_features(df)
    train_df, test_df = split_data(df_eng)
    X_train, y_train = make_xy(train_df)
    X_test, y_test = make_xy(test_df)

    feature_cols, numeric_cols, categorical_cols = get_feature_columns(df_eng)
    pre = build_preprocessor(numeric_cols, categorical_cols)

    groups_train = train_df["employee_id"].astype(str).to_numpy()
    cv = list(StratifiedGroupKFold(
        n_splits=config.CV_SPLITS, shuffle=True, random_state=config.SEED)
        .split(X_train, y_train, groups_train))

    # ---------------- Baseline: Logistic Regression ----------------
    pipe_log = Pipeline([
        ("pre", pre),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced",
                                   random_state=config.SEED)),
    ])
    with Timer("Baseline LogisticRegression"):
        pipe_log.fit(X_train, y_train)
    log_cv_scores = []
    for tr_idx, va_idx in cv:
        pipe_log.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
        pred = pipe_log.predict(X_train.iloc[va_idx])
        log_cv_scores.append(f1_score(y_train.iloc[va_idx], pred, average="macro"))
    pipe_log.fit(X_train, y_train)          # final fit on full training set
    log_cv = {"mean": float(np.mean(log_cv_scores)), "std": float(np.std(log_cv_scores)),
              "folds": [float(s) for s in log_cv_scores]}

    # ---------------- Random Forest + GridSearchCV ----------------
    pipe_rf = Pipeline([
        ("pre", pre),
        ("clf", RandomForestClassifier(class_weight="balanced",
                                       random_state=config.SEED, n_jobs=-1)),
    ])
    if quick:
        param_grid = {"clf__n_estimators": [150], "clf__max_depth": [8, None],
                      "clf__min_samples_leaf": [3]}
    else:
        param_grid = {"clf__n_estimators": [200, 400],
                      "clf__max_depth": [8, 12, None],
                      "clf__min_samples_leaf": [1, 3, 5]}

    gs = GridSearchCV(pipe_rf, param_grid=param_grid, scoring="f1_macro",
                      cv=cv, n_jobs=-1, verbose=0, refit=True)
    with Timer("RandomForest GridSearchCV"):
        gs.fit(X_train, y_train)

    rf_cv = {"mean": float(gs.best_score_),
             "std": float(gs.cv_results_["std_test_score"][gs.best_index_]),
             "folds": [float(gs.cv_results_[f"split{i}_test_score"][gs.best_index_])
                       for i in range(config.CV_SPLITS)],
             "best_params": gs.best_params_}

    cv_results_df = pd.DataFrame(gs.cv_results_).sort_values(
        "rank_test_score").reset_index(drop=True)

    # ---------------- Evaluation on untouched test set ----------------
    models = {
        "Logistic Regression (baseline)": pipe_log,
        "Random Forest (tuned)": gs.best_estimator_,
    }
    metrics = {}
    keep_cols = [c for c in ("employee_id", "cycle_id", config.TARGET) if c in test_df.columns]
    test_preds = test_df[keep_cols].copy()
    test_preds = test_preds.rename(columns={config.TARGET: "actual_band"})
    for name, model in models.items():
        y_pred = model.predict(X_test)
        metrics[name] = compute_metrics(y_test, y_pred)
        key = "logreg" if "Logistic" in name else "random_forest"
        test_preds[f"predicted_{key}"] = y_pred
        proba = model.predict_proba(X_test)
        for i, cls in enumerate(model.classes_):
            test_preds[f"proba_{key}_{cls}"] = proba[:, i].round(4)

    best_name = max(metrics, key=lambda k: metrics[k]["macro_f1"])
    best_model = models[best_name]
    best_key = "logreg" if "Logistic" in best_name else "random_forest"

    # ---------------- Persist ----------------
    results = {
        "metrics": metrics,
        "cv": {"Logistic Regression (baseline)": log_cv,
               "Random Forest (tuned)": rf_cv},
        "best_model_name": best_name,
        "best_macro_f1_test": metrics[best_name]["macro_f1"],
        "n_train_rows": int(len(X_train)),
        "n_test_rows": int(len(X_test)),
        "n_train_employees": int(train_df["employee_id"].nunique()),
        "n_test_employees": int(test_df["employee_id"].nunique()),
        "features_used": feature_cols,
        "numeric_features": numeric_cols,
        "categorical_features": categorical_cols,
        "training_seconds": round(time.perf_counter() - start, 2),
        "quick_mode": quick,
    }

    if save:
        joblib.dump(gs.best_estimator_, config.MODEL_PATH)
        joblib.dump(pipe_log, config.BASELINE_MODEL_PATH)
        save_json(results, config.METRICS_PATH)
        save_json({
            "best_model": best_name,
            "best_params": gs.best_params_,
            "cv_macro_f1": rf_cv["mean"],
            "test_macro_f1": metrics[best_name]["macro_f1"],
            "feature_columns": feature_cols,
            "numeric_features": numeric_cols,
            "categorical_features": categorical_cols,
            "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "sklearn_model_class": type(gs.best_estimator_.named_steps["clf"]).__name__,
            "seed": config.SEED,
        }, config.MODEL_METADATA_PATH)
        cv_results_df.to_csv(config.CV_RESULTS_PATH, index=False)
        test_preds.to_csv(config.TEST_PREDICTIONS_PATH, index=False)

        # Charts
        for name, model in models.items():
            key = "logreg" if "Logistic" in name else "random_forest"
            plot_confusion_matrix(
                np.array(metrics[name]["confusion_matrix"]), config.CLASS_ORDER,
                f"Confusion matrix — {name}",
                config.GRAPHS_DIR / f"{'18' if key == 'logreg' else '19'}_model_confusion_matrix_{key}.png")
        plot_model_comparison(metrics, config.GRAPHS_DIR / "17_model_comparison.png")
        plot_cv_comparison(
            {"Logistic Regression": log_cv, "Random Forest": rf_cv},
            config.GRAPHS_DIR / "20_model_cv_comparison.png")

        save_text(build_evaluation_report(results), config.EVALUATION_REPORT_PATH)

    results["models"] = models
    results["test_frame"] = test_df
    results["X_test"] = X_test
    results["y_test"] = y_test
    results["test_predictions"] = test_preds
    return results


def build_evaluation_report(results: Dict) -> str:
    """Render the markdown evaluation report from real computed metrics."""
    m_log = results["metrics"]["Logistic Regression (baseline)"]
    m_rf = results["metrics"]["Random Forest (tuned)"]
    cv_log = results["cv"]["Logistic Regression (baseline)"]
    cv_rf = results["cv"]["Random Forest (tuned)"]
    lines = [
        "# Model Evaluation Report",
        "",
        f"*Generated automatically by `src/model_training.py` — "
        f"training time {results['training_seconds']}s, seed {config.SEED}.*",
        "",
        "## Data split (group-aware: no employee appears in both sets)",
        f"- Training rows: **{results['n_train_rows']}** "
        f"({results['n_train_employees']} employees)",
        f"- Test rows: **{results['n_test_rows']}** "
        f"({results['n_test_employees']} employees)",
        f"- Features used: **{len(results['features_used'])}** "
        f"(identifiers, audit-only and leakage columns excluded)",
        "",
        "## Cross-validation (stratified, group-aware, macro-F1)",
        "| Model | CV macro-F1 (mean ± std) |",
        "|---|---|",
        f"| Logistic Regression (baseline) | {cv_log['mean']:.4f} ± {cv_log['std']:.4f} |",
        f"| Random Forest (tuned) | {cv_rf['mean']:.4f} ± {cv_rf['std']:.4f} |",
        "",
        f"Best Random Forest parameters: `{cv_rf['best_params']}`",
        "",
        "## Test-set results (untouched)",
        "| Metric | Logistic Regression | Random Forest |",
        "|---|---|---|",
        f"| Accuracy | {m_log['accuracy']:.4f} | {m_rf['accuracy']:.4f} |",
        f"| Macro precision | {m_log['macro_precision']:.4f} | {m_rf['macro_precision']:.4f} |",
        f"| Macro recall | {m_log['macro_recall']:.4f} | {m_rf['macro_recall']:.4f} |",
        f"| **Macro F1** | **{m_log['macro_f1']:.4f}** | **{m_rf['macro_f1']:.4f}** |",
        "",
        f"Selected production model: **{results['best_model_name']}** "
        f"(test macro-F1 = {results['best_macro_f1_test']:.4f})",
        "",
        "## Per-class performance (Random Forest)",
        "| Band | Precision | Recall | F1 | Support |",
        "|---|---|---|---|---|",
    ]
    for band, vals in m_rf["per_class"].items():
        lines.append(f"| {band} | {vals['precision']:.3f} | {vals['recall']:.3f} "
                     f"| {vals['f1-score']:.3f} | {int(vals['support'])} |")
    lines += [
        "",
        "## Classification report (Random Forest)",
        "```",
        m_rf["classification_report_text"].rstrip(),
        "```",
        "## Confusion matrix (Random Forest)",
        "```",
        pd.DataFrame(m_rf["confusion_matrix"],
                     index=config.CLASS_ORDER,
                     columns=config.CLASS_ORDER).to_string(),
        "```",
        "",
        "## Reading the results",
        "- **Accuracy** can flatter an imbalanced problem, so model selection "
        "uses **macro-F1** which weights the three bands equally.",
        "- Per-class recall shows which band is hardest to catch; for HR use, "
        "recall on `Low` matters because that is where timely support helps most.",
        "- The Medium band absorbs most confusion — expected, since it is the "
        "widest, most heterogeneous group and the simulation adds realistic noise.",
        "- These numbers describe a **synthetic** dataset; they demonstrate the "
        "workflow, not real-world predictive power.",
        "",
        "---",
        config.FOOTER_CREDIT,
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    res = train_and_evaluate()
    print(f"\nBest model: {res['best_model_name']}  "
          f"test macro-F1 = {res['best_macro_f1_test']:.4f}")

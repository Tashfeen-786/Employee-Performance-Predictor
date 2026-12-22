"""
Explainability — global and local.

Methods used (all verified, dependency-light):
* GLOBAL — sklearn `permutation_importance` on the untouched test set
  (pipeline-safe: it permutes RAW feature columns and measures the drop in
  macro-F1).  A secondary view uses the Random Forest's impurity-based
  importances on the transformed feature space.
* LOCAL  — feature-perturbation sensitivity: for one employee row each
  numeric feature is shifted by ±1 training-set standard deviation and the
  change in the predicted-class probability is measured.  This gives an honest
  "what drives THIS prediction" view without claiming causality.

LIMITATIONS (also stated in the app):
* Importance != causation; correlated features share / split credit.
* Permutation importance is computed on this test set only.
* Local sensitivity shows model behaviour around one point, not real-world
  counterfactuals.

Developed by Mohammad Tashfeen
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src import config
from src.preprocessing import get_feature_columns

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def global_permutation_importance(model, X_test, y_test,
                                  n_repeats: int = 5,
                                  scoring: str = "f1_macro") -> pd.DataFrame:
    """Permutation importance measured on raw input columns."""
    r = permutation_importance(model, X_test, y_test, n_repeats=n_repeats,
                               scoring=scoring, random_state=config.SEED)
    imp = pd.DataFrame({
        "feature": list(X_test.columns),
        "importance_mean": r.importances_mean,
        "importance_std": r.importances_std,
    }).sort_values("importance_mean", ascending=False).reset_index(drop=True)
    return imp


def forest_native_importance(forest_pipeline) -> pd.DataFrame:
    """Random-Forest impurity importance mapped back to transformed names."""
    try:
        pre = forest_pipeline.named_steps["pre"]
        clf = forest_pipeline.named_steps["clf"]
        names = list(pre.get_feature_names_out())
        imp = pd.DataFrame({"feature": names,
                            "importance": clf.feature_importances_})
        return imp.sort_values("importance", ascending=False).reset_index(drop=True)
    except Exception:
        return pd.DataFrame(columns=["feature", "importance"])


def plot_permutation_importance(perm_df: pd.DataFrame, out_path,
                                top_n: int = 15, title: str = None) -> str:
    top = perm_df.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.barh(top["feature"], top["importance_mean"],
            xerr=top["importance_std"], color="#2c6e9e")
    ax.set_title(title or f"Top {top_n} features — permutation importance "
                          "(drop in macro-F1 when shuffled)")
    ax.set_xlabel("Mean importance (macro-F1 decrease)")
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    return str(out_path)


def local_feature_effects(model, row: pd.Series, X_train: pd.Series = None,
                          numeric_cols: List[str] = None,
                          scale: float = 1.0) -> Dict:
    """
    Local explanation by single-feature perturbation.

    For every numeric feature the value is shifted by ±`scale` * training std
    and the model probability of the row's predicted class is re-evaluated.
    Returns the top positive / negative drivers for this prediction.
    """
    row = row.copy()
    base_proba = model.predict_proba(row.to_frame().T)[0]
    classes = list(model.classes_)
    base_pred = classes[int(np.argmax(base_proba))]
    base_p = float(np.max(base_proba))

    if numeric_cols is None:
        _, numeric_cols, _ = get_feature_columns(
            pd.DataFrame([row])) if False else (None, [], [])
    if not numeric_cols:
        numeric_cols = [c for c in row.index
                        if isinstance(row[c], (int, float, np.floating))
                        and not pd.isna(row[c])]

    effects = []
    for col in numeric_cols:
        if col not in row.index or pd.isna(row[col]):
            continue
        std = 1.0
        if X_train is not None and col in X_train.columns:
            s = X_train[col].std()
            std = float(s) if (pd.notna(s) and s > 0) else 1.0
        delta = scale * std
        for direction in (1, -1):
            perturbed = row.to_frame().T.copy()
            perturbed[col] = float(row[col]) + direction * delta
            p = float(model.predict_proba(perturbed)[0][classes.index(base_pred)])
            effects.append({"feature": col, "direction": "increase" if direction > 0 else "decrease",
                            "new_value": float(row[col]) + direction * delta,
                            "base_value": float(row[col]),
                            "delta_probability": p - base_p})

    eff_df = pd.DataFrame(effects)
    if eff_df.empty:
        return {"predicted_class": base_pred, "probability": base_p,
                "up_drivers": [], "down_drivers": [], "details": eff_df}

    # strongest push-up / push-down per feature
    per_feature = (eff_df.sort_values("delta_probability")
                   .groupby("feature", as_index=False).first()
                   .sort_values("delta_probability"))
    up = (per_feature[per_feature["delta_probability"] > 0]
          .sort_values("delta_probability", ascending=False)
          .head(5).to_dict("records"))
    down = (per_feature[per_feature["delta_probability"] <= 0]
            .sort_values("delta_probability")
            .head(5).to_dict("records"))
    return {"predicted_class": base_pred, "probability": round(base_p, 4),
            "up_drivers": up, "down_drivers": down, "details": eff_df}


def explain_single_employee(model, row: pd.Series, X_train: pd.DataFrame = None) -> Dict:
    """Bundle: prediction probabilities + local drivers for one employee row."""
    proba = model.predict_proba(row.to_frame().T)[0]
    classes = list(model.classes_)
    numeric_cols = [c for c in row.index
                    if isinstance(row[c], (int, float, np.floating))]
    local = local_feature_effects(model, row, X_train=X_train,
                                  numeric_cols=numeric_cols)
    return {
        "predicted_class": classes[int(np.argmax(proba))],
        "probabilities": {c: round(float(p), 4) for c, p in zip(classes, proba)},
        "local_explanation": local,
    }

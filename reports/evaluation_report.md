# Model Evaluation Report

*Generated automatically by `src/model_training.py` — training time 40.22s, seed 13.*

## Data split (group-aware: no employee appears in both sets)
- Training rows: **1278** (639 employees)
- Test rows: **322** (161 employees)
- Features used: **31** (identifiers, audit-only and leakage columns excluded)

## Cross-validation (stratified, group-aware, macro-F1)
| Model | CV macro-F1 (mean ± std) |
|---|---|
| Logistic Regression (baseline) | 0.7092 ± 0.0201 |
| Random Forest (tuned) | 0.7238 ± 0.0226 |

Best Random Forest parameters: `{'clf__max_depth': 12, 'clf__min_samples_leaf': 3, 'clf__n_estimators': 200}`

## Test-set results (untouched)
| Metric | Logistic Regression | Random Forest |
|---|---|---|
| Accuracy | 0.7112 | 0.7516 |
| Macro precision | 0.6956 | 0.7418 |
| Macro recall | 0.7635 | 0.7311 |
| **Macro F1** | **0.7127** | **0.7360** |

Selected production model: **Random Forest (tuned)** (test macro-F1 = 0.7360)

## Per-class performance (Random Forest)
| Band | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Low | 0.708 | 0.708 | 0.708 | 65 |
| Medium | 0.768 | 0.793 | 0.780 | 179 |
| High | 0.750 | 0.692 | 0.720 | 78 |

## Classification report (Random Forest)
```
              precision    recall  f1-score   support

        High      0.750     0.692     0.720        78
         Low      0.708     0.708     0.708        65
      Medium      0.768     0.793     0.780       179

    accuracy                          0.752       322
   macro avg      0.742     0.731     0.736       322
weighted avg      0.751     0.752     0.751       322
```
## Confusion matrix (Random Forest)
```
        Low  Medium  High
Low      46      19     0
Medium   19     142    18
High      0      24    54
```

## Reading the results
- **Accuracy** can flatter an imbalanced problem, so model selection uses **macro-F1** which weights the three bands equally.
- Per-class recall shows which band is hardest to catch; for HR use, recall on `Low` matters because that is where timely support helps most.
- The Medium band absorbs most confusion — expected, since it is the widest, most heterogeneous group and the simulation adds realistic noise.
- These numbers describe a **synthetic** dataset; they demonstrate the workflow, not real-world predictive power.

---
Developed by Mohammad Tashfeen
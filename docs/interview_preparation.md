# Interview Preparation

**Employee Performance Predictor using Data Analytics**
Developed by Mohammad Tashfeen

---

## 1. How to explain this project to an HR interviewer (60 seconds)

> "I built an employee performance predictor as a people-analytics
> demonstration project. It analyses workforce signals — training hours,
> on-time delivery, quality indicators, attendance and feedback — and estimates
> whether an employee's next review will land in a High, Medium or Low band.
> What makes it responsible is the wrapping: the model is only decision
> *support*, it explains every prediction, it audits itself for fairness across
> departments and job levels, and its recommendation engine only ever suggests
> supportive development actions — never disciplinary ones. Because real HR
> data is confidential, the whole system runs on a clearly-labelled synthetic
> company of 800 employees, and I documented exactly how the data is
> generated."

## 2. How to explain it to a technical interviewer (2 minutes)

> "It's a three-class classification pipeline built with scikit-learn. The data
> is a seeded synthetic HR dataset — 800 employees over two cycles — with a
> published latent-score labelling formula, injected missing values,
> duplicates and invalid ranges to exercise the cleaning layer. The key design
> decisions: splitting is **group-aware** with StratifiedGroupKFold on
> employee IDs so no employee leaks between train and test; preprocessing
> (median imputation, RobustScaler, one-hot encoding) is fitted only on
> training data inside a Pipeline; identifiers, the gender audit column and the
> label-generating latent score are all excluded from features to prevent
> leakage. I compared a class-balanced Logistic Regression baseline against a
> GridSearchCV-tuned Random Forest, selected on **macro-F1** because class
> shares are uneven — the tuned RF reached 0.736 macro-F1 on an untouched test
> set of 322 rows, with confusion only between adjacent bands. Explainability
> is permutation importance on the test set plus per-employee perturbation
> sensitivity; fairness is selection-rate and per-group F1 auditing; and the
> whole thing is wrapped in a 12-section Streamlit app with 57 pytest checks,
> including a live startup test."

## 3. Interview Questions & Answers (15)

**Q1. What is employee performance prediction and why do companies need it?**
It estimates how an employee is likely to perform in an upcoming review cycle
from historical work, engagement and feedback signals. Companies use it to
focus coaching and training budgets, spot high performers for retention
efforts, and support — not replace — fairer, more consistent appraisal
discussions.

**Q2. What business problem does this project solve?**
It turns scattered HR indicators into consistent, explainable estimates that
help managers and HR partners prioritise development attention, reduce
appraisal-cycle guesswork, and document *why* a decision-support flag was
raised.

**Q3. What type of data did you use?**
Structured employee data: role context (department, level, experience),
work signals (projects, delivery rate, delays), quality (bugs, review scores),
engagement (training hours, certifications), attendance, and feedback scores.
Real HR data is confidential, so the project uses a **synthetic dataset** with
a documented generation method — clearly labelled as fictional.

**Q4. Why synthetic data — isn't that cheating?**
Synthetic data is standard practice when private data is unavailable. The key
is transparency: the entire label formula and distributions are documented in
`data/dataset_provenance.md`, the target is deliberately noisy so nothing is
trivially predictable, and the pipeline accepts any lawful real CSV with the
same schema. What the project demonstrates is the *workflow*, not real-world
accuracy claims.

**Q5. Which ML models did you use and why?**
Logistic Regression as an interpretable, class-balanced baseline, and a tuned
Random Forest as the main candidate. These fit tabular data with mixed feature
types, handle non-linearities, run fast on CPU, and stay explainable enough for
HR contexts. I deliberately avoided deep learning: unnecessary here and it
would hurt interpretability.

**Q6. Why macro-F1 instead of accuracy?**
The classes are uneven (~20% Low, 58% Medium, 22% High) — a naive model could
look accurate by predicting Medium. Macro-F1 averages per-class F1 with equal
weight, so neglecting Low or High shows up immediately. For HR use, recall on
`Low` matters most because that is where timely support helps.

**Q7. How did you prevent data leakage?**
Three ways: (1) train/test splitting is group-aware — all rows of one employee
stay in one fold; (2) preprocessing is fitted on training data only, inside a
sklearn Pipeline; (3) `label_latent_score` (the score that generated the label)
and identifier columns are excluded from features — with a test asserting
they're excluded.

**Q8. What was your model's performance and how do you interpret it?**
Tuned Random Forest: accuracy 0.752, macro-F1 0.736 on an untouched test set,
vs 0.713 for the baseline. Per-class F1: Low 0.71, Medium 0.78, High 0.72.
The confusion matrix shows errors only between *adjacent* bands — never
Low↔High — which is exactly the behaviour you'd want. I also document that
these numbers describe synthetic data.

**Q9. Which features matter most, and how do you know?**
Permutation importance on the test set: on-time delivery rate,
delivery-quality index, bug count, QA defect density and the feedback
composite lead. Permutation importance is model-agnostic and measured on
unseen data. I explicitly state its limits: importance ≠ causation and
correlated features share credit.

**Q10. How do you explain an individual prediction?**
Single-feature perturbation sensitivity: I shift each numeric feature by one
training-set standard deviation and measure how the predicted-class
probability moves. The app shows "pushing up / holding down" factors per
employee — described honestly as model behaviour around one point, not a
causal counterfactual.

**Q11. How do you handle bias and fairness?**
Gender is excluded from model inputs by policy; it exists only for auditing.
I compute selection rates for the High band, accuracy and macro-F1 per
department, job level and gender, and report gaps with their support counts.
I never claim a passing check proves fairness — audits narrow risk, humans
decide. Sensitive attributes like race or religion are never collected.

**Q12. What do the recommendations engine do — could it be misused?**
It maps indicator thresholds to supportive development suggestions (learning
paths, coaching, workload reviews, mentoring), each with the triggering reason
quoted. A safety layer forbids disciplinary/termination language, and the app
states that suggestions are human-reviewable and never automatic employment
decisions. Designing the *boundaries* of the system was as important as the
model.

**Q13. What challenges did you face?**
(1) Making the synthetic target realistic — hard enough that no single feature
predicts it, but learnable; I tuned the label noise and verified with a stump
test. (2) Leakage prevention with two rows per employee — solved with group
splitting. (3) Class imbalance — solved with class weights and macro-F1
selection. (4) Keeping fairness and explanation honest — writing the
limitations as carefully as the features.

**Q14. How would you improve this project?**
Calibrate probabilities, model multi-cycle trends (improving vs declining),
add drift monitoring before each cycle, richer local explanations (SHAP),
group-aware thresholds if audits show gaps, and — most importantly — validate
the whole workflow on lawful real data with proper HR governance.

**Q15. How does this help HR teams in real life?**
It gives HR a consistent second opinion: early visibility into who may need
support, evidence-based development targeting (training budgets where they
matter), documented and auditable reasoning for every flag, and a fairness
lens that keeps human judgement in the loop. It augments managers; it does not
appraise people.

## 4. Likely follow-ups

* *"Isn't predicting performance unfair to employees?"* — It would be if used
  punitively or automatically; that's why this project is built explicitly as
  supportive decision-support with audits, explanations and human review, and
  why sensitive attributes are excluded.
* *"Why not XGBoost?"* — Valid candidate; Random Forest kept dependencies
  light and interpretability tools simple. XGBoost is listed as a future
  improvement alongside calibration.
* *"How do you know the model isn't overfitting?"* — Group-aware cross-validation
  (0.724 ± 0.023) tracks the held-out test score (0.736) closely; the untouched
  test set was never used for tuning.

---
Developed by Mohammad Tashfeen

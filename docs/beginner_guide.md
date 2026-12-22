# Beginner-Friendly Project Explanation

**Employee Performance Predictor using Data Analytics**
Developed by Mohammad Tashfeen

*No machine-learning background required — read this first.*

---

## 🤔 What does this project do?

Imagine you are an HR manager with 800 employees. Every six months you must
decide who needs coaching, who deserves recognition, and where training money
is best spent. You have data: how much training each person did, how often they
delivered work on time, how many bugs their work contained, what their manager
and peers said, and so on.

This project builds a **computer program that looks at all those signals and
estimates** whether an employee's next performance review is likely to land in
the **High**, **Medium** or **Low** band — and then explains *why*, and suggests
supportive development ideas.

Crucially: it is **advice for humans, not a decision-maker**. The app says so
on every screen.

## 🧩 The big picture, step by step

1. **Create data** — since real HR data is private, we simulate a fictional
   company of 800 employees with realistic behaviour (this is called
   *synthetic data*).
2. **Clean the data** — like real spreadsheets, our data has typos, missing
   values and duplicates. We find and fix them automatically.
3. **Look around (EDA)** — we draw charts to understand patterns *before*
   building any model. Example: employees with more training hours tend to land
   in higher bands — but that's a *pattern*, not proof that training *causes*
   better performance.
4. **Teach a model (machine learning)** — we show a computer algorithm
   thousands of examples: "here are someone's signals, and here is their actual
   band". The algorithm learns statistical patterns connecting the two.
5. **Test fairly** — we hide 20% of the data (the model has never seen it) and
   check how well the model does on those hidden cases. We also make sure no
   employee's data leaks between the "practice" set and the "exam" set.
6. **Explain** — we show which signals matter most to the model overall, and
   which factors drove one particular prediction.
7. **Check fairness** — we verify the model behaves similarly across
   departments and job levels, and we audit (but never use for prediction)
   gender.
8. **Suggest development ideas** — simple, transparent rules turn weak
   indicators into supportive suggestions ("training hours are low → suggest a
   learning path") with the reason spelled out.

## 📚 Key words explained simply

| Term | Plain meaning |
|---|---|
| **Dataset** | A big table of employees and their signals. |
| **Feature / indicator** | One column describing an employee (e.g. training hours). |
| **Target / label** | The answer we want to predict (performance band). |
| **Model** | The mathematical pattern-finder trained on examples. |
| **Classification** | Predicting a category (High/Medium/Low) instead of a number. |
| **Train / test split** | Practice data vs the final exam data the model never saw. |
| **Macro-F1** | A fair score giving all three bands equal importance. |
| **Confusion matrix** | A scorecard showing which bands got mixed up. |
| **Overfitting** | Memorising practice data instead of learning real patterns. |
| **Synthetic data** | Fictional data created by a program, not real people. |

## 🎓 Why these three bands?

Bands are how many companies actually communicate performance in appraisal
cycles. Predicting a band (rather than an exact score) is more honest: the
model gives a **probability** for each band ("73% Medium, 18% Low, 9% High"),
so nobody pretends to more precision than exists.

## 🛡️ The responsible-AI parts (important!)

* The program **never** makes decisions by itself — no firing, no promotions,
  no salaries. The suggestion engine is deliberately limited to supportive
  development ideas.
* Gender is **never** used to predict anyone's performance. It only appears in
  the fairness audit — to *check* the model treats groups similarly.
* The app is explicit that these are estimates on **fictional data**.

## ▶️ How do I run it?

```powershell
pip install -r requirements.txt
python main.py all                      # build everything (~2 minutes)
streamlit run app/streamlit_app.py      # open the dashboard
```

Full instructions (including Windows PowerShell details):
`docs/installation.md`. Something broken? See `docs/troubleshooting.md`.

---
Developed by Mohammad Tashfeen

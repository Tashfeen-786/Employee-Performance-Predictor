# Installation & Running Guide

**Employee Performance Predictor using Data Analytics**
Developed by Mohammad Tashfeen

Tested with **Python 3.12** (works on 3.12 and 3.13). Commands are given for
**Windows PowerShell** first, with macOS/Linux equivalents.

---

## 1. Prerequisites

* Python 3.12 installed and on PATH
  (check: `py -3.12 --version` · macOS/Linux: `python3 --version`)
* ~2 GB free disk space (dependencies + Playwright browser for screenshots)
* No GPU, no paid services, no cloud accounts required

## 2. Get the project

Unzip `Employee-Performance-Predictor-Complete.zip` (or clone the repository),
then open PowerShell **in the project folder**:

```powershell
cd Employee-Performance-Predictor
```

## 3. Create and activate a virtual environment

```powershell
# Windows PowerShell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

> If PowerShell blocks activation scripts:
> `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` and retry.

## 4. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 5. Build everything (data → models → reports)

```powershell
python main.py all
```

Takes about **2 minutes** (dominated by the Random Forest grid search).
Individual steps if you want them separately:

```powershell
python main.py data        # synthetic dataset + provenance
python main.py validate    # data-quality report + clean dataset
python main.py eda         # 15 analytical charts
python main.py train       # train, evaluate, persist models (~40 s)
python main.py explain     # permutation importance + local explanation
python main.py fairness    # fairness audit
python main.py reports     # batch recommendations + safety check
```

## 6. Launch the dashboard

```powershell
streamlit run app/streamlit_app.py
```

Open **http://localhost:8501** in your browser (Streamlit prints this link;
hold Ctrl/Cmd and click it). Stop the server with `Ctrl + C`.

## 7. Run the tests

```powershell
python -m pytest tests/ -q
```

Expected: **57 passed** (includes a live dashboard startup check — allow a few
extra seconds).

## 8. Generate genuine screenshots (optional)

One-time browser download (~115 MB):

```powershell
python -m playwright install chromium
```

Then:

```powershell
python scripts/capture_screenshots.py
```

This starts the real app on port 8501, drives it with Chromium and writes 18
screenshots to `images/screenshots/` (it verifies each file afterwards).

## 9. Expected outputs at a glance

| Command | Key outputs |
|---|---|
| `python main.py all` | data/, models/, outputs/, reports/, images/graphs/ |
| `streamlit run app/streamlit_app.py` | dashboard at http://localhost:8501 |
| `python -m pytest tests/ -q` | 57 passed |
| `python scripts/capture_screenshots.py` | 18 files in images/screenshots/ |

## 10. Uninstall / clean up

Deactivate the venv (`deactivate`) and delete `.venv/`. All generated data,
models and reports live inside the project folder — nothing is installed
system-wide.

---
Developed by Mohammad Tashfeen

# Troubleshooting Guide

**Employee Performance Predictor using Data Analytics**
Developed by Mohammad Tashfeen

---

## Installation problems

**`py` / `python` is not recognised (Windows)**
Install Python 3.12 from python.org and tick "Add python.exe to PATH" during
setup. Reopen PowerShell and check `py -3.12 --version`.

**PowerShell says "running scripts is disabled" when activating the venv**
Run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then
`.\.venv\Scripts\Activate.ps1` again.

**`pip install -r requirements.txt` fails with build errors**
Upgrade tooling first: `python -m pip install --upgrade pip setuptools wheel`.
Use the venv's Python (`python -m pip install -r requirements.txt`) rather than
a system pip.

**Streamlit installs but `streamlit` command is not found**
The venv is not active (prompt should show `(.venv)`), or use
`python -m streamlit run app/streamlit_app.py` instead.

## Pipeline problems

**`FileNotFoundError: Dataset not found at ... employee_data_raw.csv`**
You skipped generation. Run `python main.py data` (or `python main.py all`).

**`Model artefact not found at ... employee_perf_model.pkl`**
Run `python main.py train` first. The app also shows a friendly reminder if
artefacts are missing.

**Training seems slow**
The grid search runs 90 fits; ~40–60 s on a normal laptop CPU is expected. On
very old hardware it can take 2–3 minutes. Nothing is stuck — wait for the
`[done] RandomForest GridSearchCV` line.

**`InvalidIndexError: Reindexing only valid with uniquely valued Index objects`**
Should not occur in the shipped code (predictions merge on employee **and**
cycle). If you modified `main.py step_reports`, ensure you don't index a Series
by duplicated `employee_id` values.

**Matplotlib warning about cache directory**
Harmless — the project already redirects `MPLCONFIGDIR` to a temp folder via
`src/config.py`. You can safely ignore it if it appears in other environments.

## Dashboard problems

**Port 8501 is already in use**
Another Streamlit is running. Stop it (Ctrl+C in its terminal) or run:
`streamlit run app/streamlit_app.py --server.port 8502` and open that port.

**The dashboard shows "Artefacts not found"**
Run `python main.py all` in the project folder, then refresh the browser.

**Charts show as blank in the in-app file preview**
The sandboxed file preview blocks external scripts; the **running dashboard**
(`streamlit run ...`) renders everything. Open the app in your browser instead
of relying on the file viewer.

**`StreamlitMixedNumericTypesError` after editing the simulator**
All `number_input` bounds, steps and values must share one numeric type —
keep the `float(...)` wrappers used in `render_simulator`.

**`SyntaxError: unexpected EOF while parsing` from Streamlit while editing**
Avoid backslash line-continuations around `st.*` calls — Streamlit introspects
statement source code. Use parentheses for multi-line calls.

## Testing problems

**pytest collects 0 tests**
Run it from the project root: `cd Employee-Performance-Predictor` then
`python -m pytest tests/ -q` (the `pytest.ini` sets `testpaths`).

**`test_dashboard_startup` fails**
Check nothing else occupies port 8599; give the test up to 90 s on slow
machines; make sure `streamlit` is importable in the active environment.

## Screenshot problems

**`playwright._impl._errors.TimeoutError` waiting for a locator**
The page may still be rendering — re-run `python scripts/capture_screenshots.py`;
the script waits for Streamlit's health endpoint and uses tolerant selectors.

**Screenshots show an error page instead of the app**
Run `python main.py all` first so the dashboard has artefacts, and make sure
you capture the *final* version of the app (after any code edits, re-run the
capture script — that's what this project does).

**`Executable doesn't exist ... chromium`**
Run `python -m playwright install chromium` once.

## Still stuck?

1. Delete `models/`, `outputs/` and re-run `python main.py all`.
2. Confirm `python --version` is 3.12+ and the venv is active.
3. Check the exact commands in `docs/installation.md`.

---
Developed by Mohammad Tashfeen

"""
Automatic screenshot generation for the Employee Performance Predictor app.

Launches the REAL Streamlit application, drives it with Playwright (Chromium),
and captures genuine screenshots of every major section into images/screenshots/.

Usage:
    python scripts/capture_screenshots.py          # starts app on :8501 itself
    python scripts/capture_screenshots.py --url http://localhost:8501   # reuse

Developed by Mohammad Tashfeen
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src import config                                  # noqa: E402

APP_PATH = PROJECT_ROOT / "app" / "streamlit_app.py"
PORT = 8501
VIEWPORT = {"width": 1500, "height": 1000}


def _health_ok(port: int) -> bool:
    try:
        with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/_stcore/health", timeout=3) as r:
            return r.status == 200
    except Exception:
        return False


def start_streamlit(port: int = PORT) -> subprocess.Popen:
    proc = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", str(APP_PATH),
         "--server.port", str(port), "--server.headless", "true",
         "--browser.gatherUsageStats", "false", "--server.fileWatcherType", "none"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=str(PROJECT_ROOT))
    deadline = time.time() + 120
    while time.time() < deadline:
        if _health_ok(port):
            print(f"Streamlit healthy on port {port}")
            return proc
        if proc.poll() is not None:
            out = proc.stdout.read().decode(errors="replace")[-3000:]
            raise RuntimeError(f"streamlit exited early:\n{out}")
        time.sleep(1.5)
    proc.terminate()
    raise RuntimeError("streamlit did not become healthy in time")


def wait_page(page, ms: int = 3500):
    """Give Streamlit's rerun + chart rendering time to settle."""
    try:
        page.wait_for_load_state("networkidle", timeout=20000)
    except Exception:
        pass
    page.wait_for_timeout(ms)


def click_nav(page, label: str):
    loc = page.locator(f'label:has-text("{label}")').first
    loc.scroll_into_view_if_needed()
    loc.click()
    wait_page(page, 4200)
    # Streamlit preserves the scroll position across page switches —
    # reset the scroll container so every page starts at its top.
    page.evaluate("""() => {
        const m = document.querySelector('[data-testid="stMain"]');
        if (m) m.scrollTo({top: 0, behavior: 'instant'});
    }""")
    page.wait_for_timeout(700)


def shot(page, name: str) -> Path:
    config.SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.SCREENSHOTS_DIR / name
    page.screenshot(path=str(path))
    print(f"  captured {name}")
    return path


def run_capture(base_url: str) -> list[Path]:
    from playwright.sync_api import sync_playwright

    captured: list[Path] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport=VIEWPORT, device_scale_factor=1)
        page.goto(base_url, wait_until="domcontentloaded", timeout=90000)
        wait_page(page, 6000)

        # ---- 1. Overview dashboard -------------------------------------
        shot(page, "01_main_dashboard.png")
        captured.append(config.SCREENSHOTS_DIR / "01_main_dashboard.png")

        # ---- 2. Employee dataset preview ------------------------------
        click_nav(page, "Employee Dataset")
        shot(page, "02_dataset_preview.png")

        # ---- 3. Data quality ------------------------------------------
        click_nav(page, "Data Quality")
        shot(page, "03_data_quality_analysis.png")

        # ---- 4. Exploratory analysis ----------------------------------
        click_nav(page, "Exploratory Analysis")
        shot(page, "04_exploratory_analysis.png")

        # ---- 5. Department comparison (EDA tab) -----------------------
        try:
            tab = page.get_by_role("tab", name="Department & level")
            tab.click()
            wait_page(page, 3500)
        except Exception:
            try:
                page.locator('button:has-text("Department & level")').first.click()
                wait_page(page, 3500)
            except Exception as exc:
                print(f"  [warn] dept tab click failed: {exc}")
        shot(page, "05_department_comparison.png")

        # ---- 6. Performance distribution ------------------------------
        click_nav(page, "Performance Distribution")
        shot(page, "06_performance_distribution.png")

        # ---- 7. Model evaluation --------------------------------------
        click_nav(page, "Model Training & Evaluation")
        shot(page, "07_model_evaluation.png")

        # ---- 8. Confusion matrices (scroll down the same page) ---------
        try:
            page.locator('text=Confusion matrices').first.scroll_into_view_if_needed()
            page.wait_for_timeout(1500)
            shot(page, "08_confusion_matrix.png")
        except Exception as exc:
            print(f"  [warn] confusion-matrix scroll failed: {exc}")

        # ---- 9. Feature importance / explainability -------------------
        click_nav(page, "Explainability")
        shot(page, "09_feature_importance.png")

        def js_scroll(needle: str, block: str = "start") -> bool:
            return page.evaluate("""([txt, blk]) => {
                const els = Array.from(document.querySelectorAll('h1,h2,h3,h4,h5'));
                const el = els.find(e => e.textContent.includes(txt) &&
                                     e.getAttribute('data-stale') !== 'true');
                if (el) { el.scrollIntoView({block: blk, behavior: 'instant'}); return true; }
                return false;
            }""", [needle, block])

        def scroll_heading_to_top(needle: str, tries: int = 6) -> float:
            """Scroll a heading to the top and VERIFY it stayed there.
            Breaks early when the page can no longer scroll (bottom-clamped)."""
            top = 9999.0
            prev = 9999.0
            for _ in range(tries):
                js_scroll(needle)
                page.wait_for_timeout(700)
                top = page.evaluate("""(txt) => {
                    const els = Array.from(document.querySelectorAll('h1,h2,h3,h4,h5'));
                    const el = els.find(e => e.textContent.includes(txt) &&
                                         e.getAttribute('data-stale') !== 'true');
                    return el ? el.getBoundingClientRect().top : -1;
                }""", needle)
                if 0 <= top <= 80:
                    break
                if abs(top - prev) < 5:   # page is clamped — accept position
                    break
                prev = top
            page.wait_for_timeout(600)
            return top

        def scroll_alert_to_top(tries: int = 6) -> float:
            """Scroll the prediction success banner (stAlert) to the top."""
            top = 9999.0
            prev = 9999.0
            for _ in range(tries):
                page.evaluate("""() => {
                    const el = document.querySelector('[data-testid="stAlert"]');
                    if (el) el.scrollIntoView({block: 'start', behavior: 'instant'});
                }""")
                page.wait_for_timeout(700)
                top = page.evaluate("""() => {
                    const el = document.querySelector('[data-testid="stAlert"]');
                    return el ? el.getBoundingClientRect().top : -1;
                }""")
                if 0 <= top <= 80:
                    break
                if abs(top - prev) < 5:
                    break
                prev = top
            page.wait_for_timeout(600)
            return top

        try:
            # live-locator scroll (robust against Streamlit DOM swaps):
            # bring the per-employee explanation block's tail into view so the
            # whole section frames the viewport
            loc = page.locator('text=Factors holding the score down').first
            loc.scroll_into_view_if_needed(timeout=15000)
            page.wait_for_timeout(1500)
            loc2 = page.locator('div.epp-note').last
            loc2.scroll_into_view_if_needed(timeout=15000)
            page.wait_for_timeout(1500)
            shot(page, "10_individual_explanation.png")
        except Exception:
            pass

        # ---- 11. Prediction simulator (form) --------------------------
        click_nav(page, "Employee Prediction Simulator")
        shot(page, "11_prediction_simulator.png")

        # ---- 12. Prediction results + recommendations -----------------
        try:
            btn = page.locator('button:has-text("Predict performance band")').first
            btn.scroll_into_view_if_needed()
            btn.click()
            wait_page(page, 8000)
            t12 = scroll_alert_to_top()
            print(f"  [info] 12 result banner offset after scroll: {t12:.0f}px")
            shot(page, "12_prediction_results.png")
            try:
                t13 = scroll_heading_to_top("Supportive development")
                print(f"  [info] 13 heading offset after scroll: {t13:.0f}px")
                shot(page, "13_recommendation_results.png")
            except Exception:
                pass
        except Exception as exc:
            print(f"  [warn] prediction interaction failed: {exc}")

        # ---- 14. Recommendations page --------------------------------
        click_nav(page, "Development Recommendations")
        shot(page, "14_development_recommendations.png")

        # ---- 15. Fairness analysis ------------------------------------
        click_nav(page, "Fairness Analysis")
        shot(page, "15_fairness_analysis.png")

        # ---- 16. Reports & exports ------------------------------------
        click_nav(page, "Reports and Exports")
        shot(page, "16_reports_and_exports.png")

        # ---- 17. Project information ----------------------------------
        click_nav(page, "Project Information")
        shot(page, "17_project_information.png")

        # ---- 18. Final application interface (overview, bottom) -------
        click_nav(page, "Overview Dashboard")
        t18 = scroll_heading_to_top("What this application does")
        print(f"  [info] 18 heading offset after scroll: {t18:.0f}px")
        shot(page, "18_final_application_interface.png")

        browser.close()
    return captured


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=None, help="reuse a running app")
    args = parser.parse_args()
    config.ensure_directories()

    proc = None
    url = args.url or f"http://127.0.0.1:{PORT}"
    try:
        if args.url is None:
            proc = start_streamlit(PORT)
        else:
            deadline = time.time() + 60
            while time.time() < deadline and not _health_ok(PORT):
                time.sleep(1)
        paths = run_capture(url)
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()

    # verification — check every PNG actually written to the screenshots folder
    all_shots = sorted(config.SCREENSHOTS_DIR.glob("*.png"))
    missing = [p.name for p in all_shots if p.stat().st_size < 5000]
    print(f"\nCaptured {len(all_shots)} screenshots -> {config.SCREENSHOTS_DIR}")
    if len(all_shots) < 15 or missing:
        print(f"[warning] suspicious files: {missing or 'too few screenshots'}")
        sys.exit(1)
    print("All screenshots verified (present and non-trivial size).")


if __name__ == "__main__":
    main()

"""
Dashboard smoke tests: the Streamlit app must start and respond.

These tests launch the real app on a dedicated port and query its health
endpoint — genuine startup verification, not a mock.

Developed by Mohammad Tashfeen
"""
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = PROJECT_ROOT / "app" / "streamlit_app.py"
TEST_PORT = 8599


def _streamlit_health(port: int, timeout: float = 2.5) -> bool:
    try:
        with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/_stcore/health", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


@pytest.mark.slow
def test_app_file_exists():
    assert APP_PATH.exists()
    text = APP_PATH.read_text()
    assert "Developed by Mohammad Tashfeen" in text


@pytest.mark.slow
def test_dashboard_startup():
    """Start the app and verify the health endpoint responds."""
    proc = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", str(APP_PATH),
         "--server.port", str(TEST_PORT), "--server.headless", "true",
         "--browser.gatherUsageStats", "false"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=str(PROJECT_ROOT))
    try:
        deadline = time.time() + 90
        healthy = False
        while time.time() < deadline:
            if _streamlit_health(TEST_PORT):
                healthy = True
                break
            if proc.poll() is not None:
                out = proc.stdout.read().decode(errors="replace")[-2000:]
                pytest.fail(f"streamlit exited early:\n{out}")
            time.sleep(2)
        assert healthy, "streamlit health endpoint never became ready"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()

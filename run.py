"""Single-command launcher: FastAPI backend + Streamlit UI.

    python run.py

The FastAPI app is started on an internal port (``API_PORT``, default 8000) and
Streamlit is served on the public port (``PORT``, default 7860).  Streamlit
talks to the backend over ``BACKEND_URL``, which this launcher sets for the
child process.  This is the entrypoint used by the Docker image / Hugging Face
Space, so a single container exposes one public port.

Environment variables:
    PORT        public Streamlit port            (default 7860)
    API_PORT    internal FastAPI port            (default 8000)
    API_HOST    internal FastAPI bind address    (default 127.0.0.1)
    UI_HOST     Streamlit bind address           (default 0.0.0.0)
"""
from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import uvicorn

BASE_DIR = Path(__file__).resolve().parent
API_HOST = os.getenv("API_HOST", "127.0.0.1")
API_PORT = int(os.getenv("API_PORT", "8000"))
UI_HOST = os.getenv("UI_HOST", "0.0.0.0")
UI_PORT = int(os.getenv("PORT", "10000"))


def _port_open(host: str, port: int, timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _wait_for_api(timeout: float = 90.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if _port_open(API_HOST, API_PORT):
            return True
        time.sleep(0.5)
    return False


def _start_api() -> None:
    uvicorn.run(
        "app.main:app",
        host=API_HOST,
        port=API_PORT,
        log_level=os.getenv("LOG_LEVEL", "info").lower(),
    )

def _monitor_api() -> None:
    while True:
        time.sleep(2)

        if not _port_open(API_HOST, API_PORT):
            print(
                "[run] ERROR: FastAPI backend stopped responding.",
                file=sys.stderr,
                flush=True,
            )
            os.kill(os.getpid(), signal.SIGTERM)
            return

        
def main() -> int:
    if _port_open(API_HOST, API_PORT):
        print(f"[run] Reusing FastAPI already listening on {API_HOST}:{API_PORT}")
    else:
        print(f"[run] Starting FastAPI on {API_HOST}:{API_PORT}")
        threading.Thread(target=_start_api, name="fastapi", daemon=True).start()
        if not _wait_for_api():
            print("[run] FastAPI did not start in time.", file=sys.stderr)
            return 1

    env = dict(os.environ)
    env["BACKEND_URL"] = f"http://{API_HOST}:{API_PORT}"
    # env["UI_HOST"] = UI_HOST
    # env["GRADIO_SERVER_PORT"] = str(UI_PORT)

    # command = [sys.executable, str(BASE_DIR / "gradio_app.py")]
    env.setdefault("STREAMLIT_SERVER_HEADLESS", "true")
    env.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")

    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(BASE_DIR / "streamlit_app.py"),
        f"--server.address={UI_HOST}",
        f"--server.port={UI_PORT}",
        "--server.headless=true",
        "--server.enableCORS=false",
        "--server.enableXsrfProtection=false",
        "--server.fileWatcherType=none",
        "--browser.gatherUsageStats=false",
    ]
    print(f"[run] Starting Streamlit on {UI_HOST}:{UI_PORT}")
    
    # print(f"[run] Starting Gradio on {UI_HOST}:{UI_PORT}")
    process = subprocess.Popen(command, cwd=str(BASE_DIR), env=env)

    def _shutdown(signum, _frame) -> None:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
        raise SystemExit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    try:
        return process.wait()
    except KeyboardInterrupt:
        _shutdown(signal.SIGINT, None)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())

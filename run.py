"""Single-command launcher: starts FastAPI backend and Streamlit frontend.

Usage:
    python run.py                 # start API + Streamlit
    python run.py --backend-only  # start API only
    python run.py --frontend-only # start Streamlit only (API must already be running)
"""
import argparse
import http.client
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

from app.config import settings

ROOT = Path(__file__).resolve().parent


def port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def wait_for_backend(host: str, port: int, timeout: float = 30.0) -> bool:
    """Poll the backend root endpoint over a direct connection (bypasses system proxies).

    The root endpoint answers as soon as the app has finished startup; /health is avoided here
    because it also probes Ollama and can be slow when Ollama is not running.
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        conn = None
        try:
            conn = http.client.HTTPConnection(host, port, timeout=10)
            conn.request("GET", "/")
            response = conn.getresponse()
            response.read()
            if response.status == 200:
                return True
        except Exception:
            pass
        finally:
            if conn is not None:
                conn.close()
        time.sleep(0.5)
    return False


def terminate_process(proc: subprocess.Popen, name: str) -> None:
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            proc.terminate()
        else:
            proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=8)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    print(f"Stopped {name}.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Start AI Support Intelligence")
    parser.add_argument("--backend-only", action="store_true")
    parser.add_argument("--frontend-only", action="store_true")
    parser.add_argument("--api-port", type=int, default=settings.api_port)
    parser.add_argument("--streamlit-port", type=int, default=settings.streamlit_port)
    args = parser.parse_args()

    host = settings.api_host
    api_port = args.api_port
    st_port = args.streamlit_port
    api_url = f"http://{host}:{api_port}"
    frontend_url = f"http://{host}:{st_port}"

    if args.backend_only and args.frontend_only:
        print("Choose either --backend-only or --frontend-only, not both.")
        return 1

    def _handle_break(signum, frame):  # Windows CTRL_BREAK_EVENT -> graceful shutdown
        raise KeyboardInterrupt

    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, _handle_break)

    processes: list[tuple[str, subprocess.Popen]] = []
    env = os.environ.copy()
    env["API_BASE_URL"] = api_url
    env["PYTHONUNBUFFERED"] = "1"

    try:
        if not args.frontend_only:
            if port_in_use(host, api_port):
                print(f"ERROR: API port {api_port} is already in use. Stop the other process or pass --api-port.")
                return 1
            backend_cmd = [
                sys.executable, "-m", "uvicorn", "app.main:app",
                "--host", host, "--port", str(api_port),
            ]
            print(f"Starting FastAPI backend on {api_url} ...")
            backend = subprocess.Popen(backend_cmd, cwd=str(ROOT), env=env)
            processes.append(("backend", backend))
            if not wait_for_backend(host, api_port):
                if backend.poll() is not None:
                    print(f"ERROR: Backend exited during startup with code {backend.returncode}.")
                else:
                    print(f"ERROR: Backend did not become healthy at {api_url}/health within 30s.")
                return 1
            print(f"  Backend ready:  {api_url}  (Swagger docs: {api_url}/docs)")

        if not args.backend_only:
            if port_in_use(host, st_port):
                print(f"ERROR: Streamlit port {st_port} is already in use. Stop the other process or pass --streamlit-port.")
                return 1
            frontend_cmd = [
                sys.executable, "-m", "streamlit", "run", "frontend/dashboard.py",
                "--server.address", host,
                "--server.port", str(st_port),
                "--server.headless", "true",
                "--browser.gatherUsageStats", "false",
            ]
            print(f"Starting Streamlit dashboard on {frontend_url} ...")
            frontend = subprocess.Popen(frontend_cmd, cwd=str(ROOT), env=env)
            processes.append(("frontend", frontend))
            time.sleep(2)
            if frontend.poll() is not None:
                print(f"ERROR: Streamlit exited during startup with code {frontend.returncode}.")
                return 1
            print(f"  Frontend ready: {frontend_url}")

        print("\nAI Support Intelligence is running. Press Ctrl+C to stop.")
        if not args.backend_only and not args.frontend_only:
            print(f"  Dashboard: {frontend_url}")
            print(f"  API docs:  {api_url}/docs")

        # Wait until interrupted or a child exits unexpectedly
        while True:
            for name, proc in processes:
                code = proc.poll()
                if code is not None:
                    print(f"\n{name} process exited unexpectedly with code {code}.")
                    return 1
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nShutting down...")
        return 0
    except FileNotFoundError as exc:
        print(f"ERROR: Could not start a process: {exc}")
        return 1
    finally:
        for name, proc in reversed(processes):
            terminate_process(proc, name)


if __name__ == "__main__":
    sys.exit(main())

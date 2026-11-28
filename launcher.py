"""
launcher.py — start ProcessIQ like a normal desktop app.

Double-click the desktop shortcut (made by create_shortcut.ps1) and this script:
  1. makes sure Ollama (the local AI) is running,
  2. starts the Streamlit server quietly in the background (no terminal window),
  3. opens ProcessIQ in its own app window (pywebview) or, if that isn't
     installed, in your web browser,
  4. shuts the server down when you close the window.
Problems are written to storage/launcher.log.
"""
import os
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOG = ROOT / "storage" / "launcher.log"
OLLAMA_URL = os.getenv("OLLAMA_HOST", "http://localhost:11434")
NO_WINDOW = 0x08000000 if os.name == "nt" else 0   # Windows flag: don't pop up a console


def log(msg):
    LOG.parent.mkdir(exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}\n")


def port_open(port):
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def free_port(start=8501):
    """First port from 8501 up that nothing is using (in case ProcessIQ is already open)."""
    port = start
    while port_open(port):
        port += 1
    return port


def ensure_ollama():
    try:
        urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=2)
        return
    except Exception:
        pass
    log("Ollama not running; starting 'ollama serve'")
    try:
        subprocess.Popen(["ollama", "serve"], creationflags=NO_WINDOW,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(3)
    except FileNotFoundError:
        log("Ollama is not installed or not on PATH; the AI features will be unavailable")


def main():
    ensure_ollama()
    port = free_port()
    url = f"http://localhost:{port}"
    LOG.parent.mkdir(exist_ok=True)
    server_log = open(ROOT / "storage" / "streamlit.log", "w", encoding="utf-8")
    server = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py"),
         "--server.headless=true", f"--server.port={port}",
         "--browser.gatherUsageStats=false"],
        cwd=ROOT, creationflags=NO_WINDOW, stdout=server_log, stderr=subprocess.STDOUT)
    log(f"Streamlit started on {url} (pid {server.pid})")

    # Wait up to 60 s for the server to be ready.
    for _ in range(120):
        if port_open(port):
            break
        if server.poll() is not None:
            log("Streamlit exited early; see storage/streamlit.log")
            return
        time.sleep(0.5)

    try:
        import webview   # pywebview: shows the page in a native app window
        webview.create_window("ProcessIQ", url, width=1400, height=900, min_size=(900, 600))
        webview.start()                 # blocks until the window is closed
    except ImportError:
        log("pywebview not installed; opening the browser instead")
        webbrowser.open(url)
        server.wait()                   # keep running until the server is stopped
    except Exception as e:
        log(f"App window failed ({e}); opening the browser instead")
        webbrowser.open(url)
        server.wait()
    finally:
        if server.poll() is None:
            server.terminate()
        log("ProcessIQ closed")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log(f"Launcher crashed: {e!r}")
        raise

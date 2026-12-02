"""`python -m app` — run Vault.AI locally and open the browser."""
import threading
import webbrowser
from pathlib import Path

import uvicorn

from .config import load_env_file

if __name__ == "__main__":
    load_env_file(Path(__file__).resolve().parent.parent / ".env")
    from .main import create_app
    url = "http://127.0.0.1:8000"
    threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    print(f"Vault.AI running at {url}  (Ctrl+C to stop)")
    uvicorn.run(create_app(), host="127.0.0.1", port=8000, log_level="warning")

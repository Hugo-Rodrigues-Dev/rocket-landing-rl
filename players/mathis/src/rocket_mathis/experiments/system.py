"""Ce dont une campagne a besoin sur la machine : un serveur MLflow local, pas de mise en veille."""

import contextlib
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

RUNS_DIR = Path.cwd() / "runs"
# Sous-processus en UTF-8 : sous Windows, une sortie redirigée vers un fichier serait en cp1252
# et les « é » ou « → » de train.py feraient planter le run.
CHILD_ENV = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}


class MlflowServer:
    """Serveur MLflow local devant la base SQLite, le temps de la campagne."""

    def __init__(self, port: int = 5000):
        self.port, self.process = port, None

    def __enter__(self):
        if os.environ.get("MLFLOW_TRACKING_URI"):
            print(f"MLflow : serveur existant {os.environ['MLFLOW_TRACKING_URI'].split('@')[-1]}")
            return self
        RUNS_DIR.mkdir(exist_ok=True)
        env = {**CHILD_ENV, "MLFLOW_DISABLE_TELEMETRY": "true", "DO_NOT_TRACK": "true"}
        cmd = [sys.executable, "-m", "mlflow", "server", "--port", str(self.port)]
        cmd += ["--backend-store-uri", f"sqlite:///{RUNS_DIR / 'mlflow.db'}"]
        cmd += ["--artifacts-destination", str(RUNS_DIR / "mlflow-artifacts")]
        self.log = open(RUNS_DIR / "mlflow-server.log", "a", encoding="utf-8")
        self.process = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT, env=env)
        url = f"http://127.0.0.1:{self.port}"
        for _ in range(60):
            try:
                urllib.request.urlopen(f"{url}/health", timeout=1)
                break
            except OSError:
                time.sleep(1)
        else:
            raise RuntimeError(f"le serveur MLflow ne répond pas, voir {RUNS_DIR / 'mlflow-server.log'}")
        os.environ["MLFLOW_TRACKING_URI"] = CHILD_ENV["MLFLOW_TRACKING_URI"] = url
        print(f"MLflow : serveur local {url} (interface ouverte pendant la campagne)")
        return self

    def __exit__(self, *exc):
        if self.process:
            if sys.platform == "win32":  # mlflow server lance des processus uvicorn : tout l'arbre
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(self.process.pid)], capture_output=True)
            self.process.terminate()
            self.process.wait(timeout=30)
            self.log.close()
            os.environ.pop("MLFLOW_TRACKING_URI", None)
            CHILD_ENV.pop("MLFLOW_TRACKING_URI", None)


@contextlib.contextmanager
def keep_awake():
    """Empêche la mise en veille tant que la campagne tourne ; rien n'est changé dans les réglages.
    Windows : SetThreadExecutionState ; macOS : caffeinate ; ailleurs : rien."""
    if sys.platform == "win32":
        import ctypes

        es_continuous, es_system_required = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(es_continuous | es_system_required)
        try:
            yield
        finally:
            ctypes.windll.kernel32.SetThreadExecutionState(es_continuous)
    elif sys.platform == "darwin":
        caffeinate = subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
        try:
            yield
        finally:
            caffeinate.terminate()
    else:
        yield

"""Suivi des expériences, commun aux trois : WandB (imposé par le sujet) et MLflow.

Chaque suivi reçoit la même chose : les paramètres du run, tout ce que Stable-Baselines3
journalise pendant l'entraînement (via un KVWriter), les résultats finaux et les fichiers à garder.

    info = RunInfo(name, run_dir, params, group="hugo", tags=["phase0", "ppo"])
    trackers = start_trackers(["wandb", "mlflow"], info, runs_dir)
    model.set_logger(Logger(None, [HumanOutputFormat(sys.stdout), *(t.writer() for t in trackers)]))
    model.learn(...)
    for t in trackers:
        t.summary({"contract/success_rate": 0.97})
        t.artifact(run_dir / "evaluation.json")
        t.finish()

WandB : en ligne si `wandb login` a été fait, sinon hors ligne (`wandb sync <run_dir>/wandb/...`).
MLflow : le serveur de MLFLOW_TRACKING_URI s'il est défini (variable d'environnement ou fichier
.env à la racine, ignoré par git), avec MLFLOW_TRACKING_USERNAME et MLFLOW_TRACKING_PASSWORD ;
sinon une base locale <runs_dir>/mlflow.db. Voir common/README.md pour le serveur partagé.
"""

import netrc
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from stable_baselines3.common.logger import KVWriter

PROJECT = "rocket-landing-rl"
TRACKERS = ("wandb", "mlflow")


@dataclass
class RunInfo:
    name: str
    run_dir: Path  # dossier du run (WandB y range ses fichiers)
    params: dict  # paramètres du run, éventuellement imbriqués (config de l'environnement)
    group: str  # prénom : regroupe les runs de chacun dans WandB et MLflow
    tags: list[str] = field(default_factory=list)


def numbers(values: dict) -> dict[str, float]:
    """Les seules valeurs numériques (SB3 journalise aussi du texte)."""
    return {k: float(v) for k, v in values.items() if isinstance(v, int | float | np.number)}


def flatten(params: dict, prefix: str = "") -> dict[str, str]:
    """{"env": {"gamma": 0.998}} → {"env.gamma": "0.998"} (MLflow n'accepte que des paramètres plats)."""
    flat = {}
    for key, value in params.items():
        if isinstance(value, dict):
            flat.update(flatten(value, f"{prefix}{key}."))
        else:
            flat[f"{prefix}{key}"] = str(value)
    return flat


class _Writer(KVWriter):
    def __init__(self, log):
        self.log = log

    def write(self, key_values, key_excluded, step=0):
        self.log(numbers(key_values), step)

    def close(self):
        pass


# ---------------------------------------------------------------------------- WandB


def wandb_host() -> str:
    """Serveur W&B configuré. Ce n'est plus forcément api.wandb.ai : `wandb login` enregistre
    aujourd'hui la clé pour api.forge.coreweave.com. WANDB_BASE_URL l'emporte, comme pour wandb."""
    from urllib.parse import urlparse

    from wandb.sdk.wandb_settings import Settings

    return urlparse(os.environ.get("WANDB_BASE_URL") or Settings().base_url).hostname


def wandb_mode(requested: str) -> str:
    """auto : en ligne si une clé W&B est disponible (WANDB_API_KEY ou `wandb login` pour le
    serveur configuré), sinon hors ligne."""
    if requested != "auto":
        return requested
    if os.environ.get("WANDB_API_KEY"):
        return "online"
    return "online" if has_netrc_key(wandb_host()) else "offline"


def netrc_files() -> list[Path]:
    """Fichiers où `wandb login` range la clé : $NETRC, sinon ~/.netrc, ou ~/_netrc sous Windows
    (le module netrc de Python ne lit que ~/.netrc)."""
    if os.environ.get("NETRC"):
        return [Path(os.environ["NETRC"])]
    home = Path.home()
    return [home / ".netrc", home / "_netrc"]


def has_netrc_key(host: str) -> bool:
    for path in netrc_files():
        try:
            if netrc.netrc(str(path)).authenticators(host) is not None:
                return True
        except (FileNotFoundError, netrc.NetrcParseError):
            continue
    return False


class WandbTracker:
    def __init__(self, info: RunInfo, mode: str = "auto"):
        import wandb

        self._wandb = wandb
        self.run = wandb.init(
            project=PROJECT,
            group=info.group,
            name=info.name,
            tags=info.tags,
            config=info.params,
            mode=wandb_mode(mode),
            dir=info.run_dir,
        )

    def writer(self) -> KVWriter:
        return _Writer(lambda values, step: self._wandb.log(values, step=step))

    def summary(self, metrics: dict) -> None:
        self.run.summary.update(numbers(metrics))

    def artifact(self, path: Path) -> None:
        self.run.save(str(path), base_path=str(path.parent), policy="now")

    def finish(self) -> None:
        self.run.finish()


# ---------------------------------------------------------------------------- MLflow


def mlflow_uri(runs_dir: Path) -> str:
    """Serveur partagé (MLFLOW_TRACKING_URI, éventuellement lu dans .env), sinon base locale."""
    from dotenv import find_dotenv, load_dotenv

    load_dotenv(find_dotenv(usecwd=True))  # n'écrase pas les variables déjà définies
    return os.environ.get("MLFLOW_TRACKING_URI") or f"sqlite:///{runs_dir / 'mlflow.db'}"


class MlflowTracker:
    def __init__(self, info: RunInfo, runs_dir: Path):
        # MLflow envoie par défaut des statistiques d'usage : on les coupe, tout reste en local.
        for var in ("MLFLOW_DISABLE_TELEMETRY", "DO_NOT_TRACK", "MLFLOW_DISABLE_AGENT_HINT"):
            os.environ.setdefault(var, "true")
        import mlflow

        self._mlflow = mlflow
        runs_dir.mkdir(parents=True, exist_ok=True)
        uri = mlflow_uri(runs_dir)
        local = uri.startswith("sqlite:")
        mlflow.set_tracking_uri(uri)
        if mlflow.get_experiment_by_name(PROJECT) is None:
            artifacts = (runs_dir / "mlflow-artifacts").as_uri() if local else None  # serveur : son stockage
            mlflow.create_experiment(PROJECT, artifact_location=artifacts)
        print(f"MLflow : {'base locale' if local else 'serveur partagé'} {uri.split('@')[-1]}", flush=True)
        mlflow.set_experiment(PROJECT)
        self.run = mlflow.start_run(
            run_name=info.name, tags={"group": info.group, **dict.fromkeys(info.tags, "")}
        )
        mlflow.log_params(flatten(info.params))

    def writer(self) -> KVWriter:
        return _Writer(lambda values, step: self._mlflow.log_metrics(values, step=step))

    def summary(self, metrics: dict) -> None:
        self._mlflow.log_metrics(numbers(metrics))

    def artifact(self, path: Path) -> None:
        self._mlflow.log_artifact(str(path))

    def finish(self) -> None:
        self._mlflow.end_run()


def start_trackers(names: list[str], info: RunInfo, runs_dir: Path, wandb: str = "auto") -> list:
    """Démarre les suivis demandés (`wandb`, `mlflow`), dans cet ordre."""
    trackers = []
    for name in names:
        if name == "wandb" and wandb != "disabled":
            trackers.append(WandbTracker(info, wandb))
        elif name == "mlflow":
            trackers.append(MlflowTracker(info, runs_dir))
    return trackers

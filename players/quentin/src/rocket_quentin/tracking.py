import argparse
import json
import os
from pathlib import Path

from rocket_common.tracking import PROJECT, has_netrc_key, wandb_host, wandb_mode

TEAM = "quentin-bouchot-cpe-lyon-formation-continue"
TRAINING_TAG = "quentin-training"


def add_wandb_argument(parser: argparse.ArgumentParser, *, evaluation: bool = False) -> None:
    parser.add_argument(
        "--wandb",
        choices=("auto", "online", "offline", "disabled"),
        default="disabled" if evaluation else "auto",
        help=(
            "suivi W&B désactivé par défaut pour les évaluations indépendantes"
            if evaluation
            else "suivi W&B, par défaut en ligne si authentifié"
        ),
    )


def configure_wandb(requested: str) -> str:
    """Dirige les expériences vers le projet d'équipe et résout le mode de stockage."""
    os.environ.setdefault("WANDB_ENTITY", TEAM)
    os.environ.setdefault("WANDB_DISABLE_CODE", "true")
    os.environ.setdefault("WANDB_DISABLE_GIT", "true")
    if requested == "auto":
        requested = os.environ.get("WANDB_MODE", "auto")
    mode = wandb_mode(requested)
    if mode == "offline" and requested == "auto":
        # Forge reconnaît aussi les identifiants stockés par le SDK sous api.wandb.ai.
        if wandb_host() == "api.forge.coreweave.com" and has_netrc_key("api.wandb.ai"):
            return "online"
    return mode


def log_training_checkpoint(run, *paths: Path) -> None:
    """Publie les fichiers nécessaires pour rejouer le modèle depuis son run."""
    if run.disabled:
        return
    import wandb

    artifact = wandb.Artifact(f"quentin-checkpoint-{run.id}", type="model")
    for path in paths:
        artifact.add_file(str(path), name=path.name)
    run.log_artifact(artifact)


def evaluation_metrics(report: dict, prefix: str = "") -> dict[str, int | float]:
    metrics = {}
    for key, value in report.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            metrics.update(evaluation_metrics(value, f"{name}/"))
        elif type(value) in (int, float, bool):
            metrics[name] = value
    return metrics


def track_evaluation(
    name: str,
    report: dict,
    *,
    algorithm: str,
    mode: str,
    config: dict,
    out: Path | None = None,
) -> None:
    mode = configure_wandb(mode)
    if mode == "disabled":
        return
    import wandb

    tags = [algorithm, "evaluation"]
    phases = config.get("phases", [config.get("phase")])
    tags.extend(f"phase{phase}" for phase in phases if phase is not None)
    directory = out.resolve().parent if out is not None else Path.cwd()
    with wandb.init(
        project=PROJECT,
        group="quentin",
        job_type="evaluation",
        name=name,
        tags=tags,
        config={"simulator_protocol": "pre-contract-v2", **config},
        mode=mode,
        dir=str(directory),
    ) as run:
        summary = report.get("summary", report)
        run.log(evaluation_metrics(summary, "evaluation/"))
        report_path = Path(run.dir) / "evaluation.json"
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        run.save(str(report_path), base_path=run.dir, policy="now")

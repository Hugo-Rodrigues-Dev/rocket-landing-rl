"""Le suivi MLflow commun enregistre paramètres, métriques d'entraînement, résultats et fichiers."""

import mlflow

from rocket_common.tracking import PROJECT, MlflowTracker, RunInfo, flatten, numbers


def test_flatten_and_numbers():
    assert flatten({"algo": "ppo", "env": {"gamma": 0.998, "altitude": (80, 120)}}) == {
        "algo": "ppo",
        "env.gamma": "0.998",
        "env.altitude": "(80, 120)",
    }
    assert numbers({"a": 1, "b": 2.5, "c": "texte", "d": None}) == {"a": 1.0, "b": 2.5}


def test_mlflow_tracker_records_a_run(tmp_path):
    params = {"algo": "ppo", "env": {"gamma": 0.998}}
    info = RunInfo(name="essai", run_dir=tmp_path, params=params, group="hugo", tags=["ppo"])
    tracker = MlflowTracker(info, tmp_path)
    writer = tracker.writer()
    for step in (100, 200):
        writer.write({"rollout/ep_rew_mean": step / 10, "time/algo": "ppo"}, {}, step)
    tracker.summary({"contract/success_rate": 1.0, "contract/precision_median_m": None})
    (tmp_path / "evaluation.json").write_text("{}")
    tracker.artifact(tmp_path / "evaluation.json")
    tracker.finish()

    client = mlflow.MlflowClient(f"sqlite:///{tmp_path / 'mlflow.db'}")
    run = client.search_runs([client.get_experiment_by_name(PROJECT).experiment_id])[0]
    assert run.info.run_name == "essai" and "ppo" in run.data.tags
    assert run.data.tags["group"] == "hugo"
    assert run.data.params == {"algo": "ppo", "env.gamma": "0.998"}
    assert run.data.metrics["contract/success_rate"] == 1.0
    history = client.get_metric_history(run.info.run_id, "rollout/ep_rew_mean")
    assert [(m.step, m.value) for m in history] == [(100, 10.0), (200, 20.0)]
    assert [a.path for a in client.list_artifacts(run.info.run_id)] == ["evaluation.json"]


def test_mlflow_uses_the_shared_server_when_configured(tmp_path, monkeypatch):
    """MLFLOW_TRACKING_URI (variable ou .env) remplace la base locale : c'est le serveur partagé."""
    from rocket_common.tracking import mlflow_uri

    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.chdir(tmp_path)
    assert mlflow_uri(tmp_path) == f"sqlite:///{tmp_path / 'mlflow.db'}"
    (tmp_path / ".env").write_text("MLFLOW_TRACKING_URI=https://exemple.org/equipe.mlflow\n")
    assert mlflow_uri(tmp_path) == "https://exemple.org/equipe.mlflow"
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)


def test_wandb_mode_finds_the_key_for_the_configured_server(tmp_path, monkeypatch):
    """`wandb login` enregistre la clé pour le serveur configuré (aujourd'hui api.forge.coreweave.com),
    plus forcément api.wandb.ai : auto doit passer en ligne dans les deux cas."""
    from rocket_common import tracking

    path = tmp_path / "netrc"
    path.write_text("machine api.forge.coreweave.com\n  login user\n  password secret\n")
    path.chmod(0o600)
    monkeypatch.setenv("NETRC", str(path))
    monkeypatch.delenv("WANDB_API_KEY", raising=False)

    monkeypatch.setenv("WANDB_BASE_URL", "https://api.forge.coreweave.com")
    assert tracking.wandb_mode("auto") == "online"
    monkeypatch.setenv("WANDB_BASE_URL", "https://api.wandb.ai")
    assert tracking.wandb_mode("auto") == "offline"  # pas de clé pour ce serveur
    monkeypatch.setenv("WANDB_API_KEY", "x")
    assert tracking.wandb_mode("auto") == "online"
    assert tracking.wandb_mode("disabled") == "disabled"


def test_windows_netrc_is_found(tmp_path, monkeypatch):
    """Sous Windows, `wandb login` écrit ~/_netrc, que le module netrc de Python ne lit pas seul."""
    from rocket_common import tracking

    (tmp_path / "_netrc").write_text("machine api.forge.coreweave.com\n  login user\n  password secret\n")
    (tmp_path / "_netrc").chmod(0o600)
    monkeypatch.delenv("NETRC", raising=False)
    monkeypatch.setattr(tracking.Path, "home", staticmethod(lambda: tmp_path))
    assert tracking.has_netrc_key("api.forge.coreweave.com")
    assert not tracking.has_netrc_key("api.wandb.ai")

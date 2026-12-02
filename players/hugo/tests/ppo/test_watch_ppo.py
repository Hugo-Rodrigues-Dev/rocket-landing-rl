"""Vérifie le déclenchement et la conservation du candidat évalué."""

import json
from types import SimpleNamespace

from rocket_hugo.ppo import watch_ppo


# Une réussite au palier courant ne remplace jamais un contrôle complet.
def test_watch_waits_for_three_stable_full_checks(tmp_path, monkeypatch):
    history = tmp_path / "history.json"
    called = []
    candidate = tmp_path / "validated.zip"

    def validate(run):
        called.append(run)
        return candidate

    monkeypatch.setattr(watch_ppo, "_validate_candidate", validate)
    checks = [{"development_landed": score} for score in (18, 17, 18, 20)]
    checks.extend([{"landed": 20}] * 4)
    history.write_text(json.dumps(checks), encoding="utf-8")
    assert watch_ppo.watch(tmp_path, once=True) is None
    assert not called

    checks.append({"development_landed": 18})
    history.write_text(json.dumps(checks), encoding="utf-8")
    assert watch_ppo.watch(tmp_path, once=True) == candidate
    assert called == [tmp_path]


# Un résultat à 89 échoue ; un résultat à 90 conserve les octets effectivement évalués.
def test_validation_saves_the_exact_checkpoint(tmp_path, monkeypatch):
    live = tmp_path / "best-full.zip"
    evaluated = []

    def load(snapshot, **kwargs):
        return SimpleNamespace(num_timesteps=8192, data=snapshot.read())

    def evaluate(model, level, seeds, *, phase):
        assert phase == 1
        assert list(seeds) == list(range(10000, 10100))
        evaluated.append(model.data)
        live.write_bytes(b"newer")
        return {"landed": 89 if model.data == b"first" else 90}

    monkeypatch.setattr(watch_ppo.PPO, "load", load)
    monkeypatch.setattr(watch_ppo, "evaluate_model", evaluate)
    live.write_bytes(b"first")
    assert watch_ppo._validate_candidate(tmp_path) is None
    live.write_bytes(b"first")
    assert watch_ppo._validate_candidate(tmp_path) is None
    assert evaluated == [b"first"]

    live.write_bytes(b"second")
    validated = watch_ppo._validate_candidate(tmp_path)
    assert validated.read_bytes() == b"second"
    assert live.read_bytes() == b"newer"

"""Les règles de choix de la finale, fixées avant de voir les résultats."""

import json

import pytest

from rocket_mathis.experiments.selection import _set_args, choose_config, flown_phases


def _runs(tmp_path, prefix, scores):
    for seed, score in enumerate(scores):
        (tmp_path / f"{prefix}-s{seed}").mkdir()
        (tmp_path / f"{prefix}-s{seed}" / "evaluation.json").write_text(json.dumps({"success_rate": score}))


@pytest.mark.parametrize(
    ("results", "expected"),
    [
        # la meilleure moyenne, nettement devant
        ({"v2": [0.9] * 4, "v2-sde": [0.97] * 4, "v1": [0.92] * 4}, "v2-sde"),
        # à moins de 2 points : la plus régulière (pire graine la plus haute)
        ({"v2": [0.99, 0.99, 0.99, 0.87], "v2-poussee": [0.95, 0.95, 0.95, 0.95]}, "v2-poussee"),
        # à égalité : la plus simple, dans l'ordre des candidats (v2 d'abord)
        ({"v2-sde": [0.95] * 4, "v2": [0.95] * 4}, "v2"),
        # une seule graine terminée ne compte pas
        ({"v2": [0.9] * 4, "v2-sde": [1.0]}, "v2"),
    ],
)
def test_config_rule(tmp_path, results, expected):
    prefixes = {"v1": "vent-calme"}
    for name, scores in results.items():
        _runs(tmp_path, prefixes.get(name, f"observation-{name}"), scores)
    assert choose_config(tmp_path)[0] == expected


def test_overrides_and_phases():
    args = ("--normalize-reward", "--sde", "--set", "single_burn=true", "reward.w_touch=30", "--lr", "1e-4")
    assert _set_args(args) == ["single_burn=true", "reward.w_touch=30"]
    assert flown_phases(2) == (2, 3, 4) and flown_phases(0) == (0, 1) and flown_phases(4) == (4,)

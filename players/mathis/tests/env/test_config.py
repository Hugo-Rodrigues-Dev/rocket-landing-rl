"""EnvConfig : réglages regroupés, modifications en ligne de commande, tâche du contrat."""

import pytest

from rocket_mathis.env.config import EnvConfig


def test_overrides_accept_paths_and_unique_names():
    c = EnvConfig(phase=2).with_overrides(["fuel.mass=80", "w_fuel=2", "cone_slope=0", "heading_frame=false"])
    assert c.fuel.mass == 80 and c.reward.w_fuel == 2 and c.guidance.cone_slope == 0 and not c.heading_frame
    with pytest.raises(KeyError):
        EnvConfig().with_overrides(["fuel_mass=80"])  # anciens noms à plat : remplacés par fuel.mass
    assert EnvConfig().with_overrides(["waves.tilt_period=7,9"]).waves.tilt_period == (7.0, 9.0)
    with pytest.raises(KeyError):
        EnvConfig().with_overrides(["inconnu=1"])
    with pytest.raises(ValueError):
        EnvConfig().with_overrides(["waves.curriculum=peut-être"])


def test_contract_keeps_agent_choices_and_restores_the_task():
    """Une ablation de récompense est jugée sur la vraie tâche : contract() remet le départ, la
    barge, le carburant et les vagues du contrat, et garde les choix de l'agent."""
    custom = EnvConfig(phase=3).with_overrides(
        ["gamma=0.99", "w_touch=15", "guidance.cone_slope=0", "waves.curriculum=false", "fuel.mass=80"]
    )
    contract = custom.at_difficulty(0.3).contract()
    assert contract.reward == custom.reward and contract.guidance == custom.guidance
    assert not contract.waves.curriculum
    assert contract.fuel.mass == 50 and contract.start == EnvConfig().start
    assert contract.waves.tilt_deg == 2.1

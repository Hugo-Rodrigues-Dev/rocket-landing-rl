"""Vérifie quand le PPO spécialisé prend la main et la conserve."""

import pytest

from rocket_hugo.ppo.terminal_ppo import RelayPolicy


def _observation(height_m, speed_m_s):
    return (0, 0, height_m / 100, 0, 0, speed_m_s / 20)


def test_relay_switches_only_before_contact_and_stays_with_specialist():
    policy = RelayPolicy(lambda _: ("approche",), lambda _: ("pose",), 2)
    info = {"impact_vertical_m_s": None, "time_s": 12}
    assert policy.command(_observation(2.1, -1), info) == ("approche",)
    assert policy.command(_observation(1.9, 1), info) == ("approche",)
    assert policy.command(_observation(1.9, -1), info) == ("pose",)
    assert policy.handover_time_s == 12
    assert policy.command(_observation(3, 1), info) == ("pose",)

    policy.reset()
    assert policy.handover_time_s is None
    info["impact_vertical_m_s"] = -0.5
    assert policy.command(_observation(1.0, -1), info) == ("approche",)


@pytest.mark.parametrize("height", [0, -1, float("nan")])
def test_relay_rejects_invalid_height(height):
    with pytest.raises(ValueError, match="hauteur"):
        RelayPolicy(None, None, height)

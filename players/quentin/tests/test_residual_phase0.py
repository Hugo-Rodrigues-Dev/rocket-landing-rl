import numpy as np
import pytest

from rocket_quentin.common.env import RocketLandingEnv
from rocket_quentin.pilot.pilot_lateral import lateral_action
from rocket_quentin.residual import phase0


def test_zero_correction_flies_like_the_quentin_pilot():
    base = RocketLandingEnv(phase=0)
    experiment = phase0.ResidualPhase0()
    try:
        observation, _ = base.reset(seed=7200)
        experiment.reset(seed=7200)
        _, base_reward, *base_end, base_info = base.step(lateral_action(observation))
        _, reward, *end, info = experiment.step(np.zeros(3))
        np.testing.assert_array_equal(base.data.qpos, experiment.env.data.qpos)
        np.testing.assert_array_equal(base.data.qvel, experiment.env.data.qvel)
        assert end == base_end
        assert info["outcome"] == base_info["outcome"]
        assert info["correction_norm"] == 0
        assert reward == pytest.approx(base_reward - 0.015 - 0.001 * min(info["distance_to_center_m"], 30))
    finally:
        base.close()
        experiment.close()


@pytest.mark.parametrize(
    ("pilot", "expected"),
    [([0.2, 0.2, -0.1], [0.32, 0.42, -0.32]), ([0.95, 0.9, -0.95], [1, 1, -1]), ([-1, 0, 0], [-1, 0, 0])],
)
def test_residual_uses_hugo_scales_and_respects_engine_cutoff(monkeypatch, pilot, expected):
    monkeypatch.setattr(phase0, "lateral_action", lambda obs: pilot)
    base = RocketLandingEnv(phase=0)
    experiment = phase0.ResidualPhase0()
    try:
        base.reset(seed=7200)
        experiment.reset(seed=7200)
        base.step(expected)
        experiment.step(np.array([1.0, 1.0, -1.0]))
        np.testing.assert_allclose(base.data.qvel, experiment.env.data.qvel)
    finally:
        base.close()
        experiment.close()

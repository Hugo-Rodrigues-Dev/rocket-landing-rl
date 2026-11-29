import numpy as np
import pytest

from rocket_quentin.common.env import RocketLandingEnv
from rocket_quentin.pilot.reference import reference_action
from rocket_quentin.residual import phase0


@pytest.mark.parametrize("phase", range(5))
def test_zero_correction_flies_like_the_quentin_pilot(phase):
    base = RocketLandingEnv(phase=phase)
    experiment = phase0.ResidualPhase0(phase=phase)
    try:
        observation, _ = base.reset(seed=7200)
        adapted, _ = experiment.reset(seed=7200)
        assert adapted.shape == experiment.observation_space.shape == (19,)
        assert experiment.action_space.shape == (3,)
        _, base_reward, *base_end, base_info = base.step(reference_action(observation, phase))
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


def test_phase_four_keeps_the_pilot_rcs_with_direct_share(monkeypatch):
    monkeypatch.setattr(phase0, "reference_action", lambda obs, phase: [0.2, 0.2, -0.1, 0.7, -0.4, 0.2])
    base = RocketLandingEnv(phase=4)
    experiment = phase0.ResidualPhase0(0.1, phase=4)
    try:
        base.reset(seed=7200)
        experiment.reset(seed=7200)
        base.step([0.388, 0.478, -0.388, 0.7, -0.4, 0.2])
        experiment.step(np.array([1.0, 1.0, -1.0]))
        np.testing.assert_allclose(base.data.qvel, experiment.env.data.qvel, atol=1e-12)
        np.testing.assert_array_equal(base._rcs, experiment.env._rcs)
    finally:
        base.close()
        experiment.close()


def test_phase_four_policy_corrects_the_rcs_with_the_engine_off(monkeypatch):
    monkeypatch.setattr(phase0, "reference_action", lambda obs, phase: [-1.0, 0.0, 0.0, 0.7, -0.4, 0.2])
    base = RocketLandingEnv(phase=4)
    experiment = phase0.ResidualPhase0(phase=4, policy_phase=4)
    try:
        base.reset(seed=7200)
        observation, _ = experiment.reset(seed=7200)
        assert observation.shape == experiment.observation_space.shape == (31,)
        assert observation[17] == 1.0
        assert experiment.action_space.shape == (6,)
        base.step([-1.0, 0.0, 0.0, 0.92, -0.18, 0.42])
        _, _, _, _, info = experiment.step(np.ones(6))
        np.testing.assert_allclose(base.data.qvel, experiment.env.data.qvel, atol=1e-12)
        np.testing.assert_allclose(info["abs_rcs_delta_nm"], [220, 220, 22])
    finally:
        base.close()
        experiment.close()


@pytest.mark.parametrize("phase", range(4))
@pytest.mark.parametrize("direct_share", (0.0, 1.0))
def test_phase_four_policy_transfers_to_earlier_phases(phase, direct_share):
    base = phase0.ResidualPhase0(direct_share, phase=phase)
    transfer = phase0.ResidualPhase0(direct_share, phase=phase, policy_phase=4)
    try:
        original, _ = base.reset(seed=7200)
        observation, _ = transfer.reset(seed=7200)
        state = transfer.pilot_observation
        assert observation.shape == (31,)
        assert transfer.action_space.shape == (6,)
        np.testing.assert_array_equal(observation[:15], original[:15])
        np.testing.assert_array_equal(observation[15:17], state[15:17] / 20 if phase >= 1 else [0, 0])
        assert observation[17] == (1.0 if phase >= 2 else 0.0)
        np.testing.assert_array_equal(observation[18:21], state[18:21] if phase >= 3 else [0, 0, 1])
        np.testing.assert_array_equal(observation[21:24], state[21:24] / 2 if phase >= 3 else [0, 0, 0])
        assert observation[24] == (state[24] / 20 if phase >= 3 else 0)
        np.testing.assert_array_equal(observation[25:27], [0, 0])
        np.testing.assert_array_equal(observation[-4:], original[-4:])

        base.step([0.9, 0.5, -0.5])
        _, _, _, _, info = transfer.step([0.9, 0.5, -0.5, 1, -1, 1])
        np.testing.assert_array_equal(transfer.env.data.qpos, base.env.data.qpos)
        np.testing.assert_array_equal(transfer.env.data.qvel, base.env.data.qvel)
        assert "abs_rcs_delta_nm" not in info
    finally:
        base.close()
        transfer.close()


@pytest.mark.parametrize(
    ("direct_share", "pilot", "expected"),
    [
        (0, [0.2, 0.2, -0.1], [0.32, 0.42, -0.32]),
        (0, [0.95, 0.9, -0.95], [1, 1, -1]),
        (0, [-1, 0, 0], [-1, 0, 0]),
        (0.1, [0.2, 0.2, -0.1], [0.388, 0.478, -0.388]),
        (0.1, [-1, 0, 0], [-0.8, 0.1, -0.1]),
        (1, None, [1, 1, -1]),
    ],
)
def test_command_blends_residual_and_direct_actions(monkeypatch, direct_share, pilot, expected):
    def pilot_action(_):
        if pilot is None:
            pytest.fail("La commande entièrement directe ne doit pas appeler le pilote.")
        return pilot

    monkeypatch.setattr(phase0, "lateral_action", pilot_action)
    base = RocketLandingEnv(phase=0)
    experiment = phase0.ResidualPhase0(direct_share)
    try:
        base.reset(seed=7200)
        experiment.reset(seed=7200)
        base.step(expected)
        experiment.step(np.array([1.0, 1.0, -1.0]))
        np.testing.assert_allclose(base.data.qvel, experiment.env.data.qvel, atol=1e-12)
    finally:
        base.close()
        experiment.close()

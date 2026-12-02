"""Vérifie que la reprise garde le temps et la dynamique de la barge."""

import mujoco
import numpy as np
import pytest

from rocket_hugo.ppo.terminal_ppo import STATE, TerminalCurriculum
from rocket_hugo.simulation.phase1_env import MovingBargeEnv


def test_bank_restores_observation_and_progress():
    env = MovingBargeEnv()
    env.reset(seed=4100)
    raw, _, terminated, truncated, info = env.step((0, 0, 0))
    assert not (terminated or truncated)
    state = np.empty(mujoco.mj_stateSize(env.model, STATE))
    mujoco.mj_getState(env.model, env.data, state, STATE)
    bank = {
        "states": state[None, :],
        "targets": env._target_velocity[None, :],
        "decisions": np.array([env._decisions]),
        "seeds": np.array([4100]),
    }
    terminal = TerminalCurriculum(bank, observe_deck_velocity=False)
    try:
        _, restored = terminal.reset(seed=4)
        np.testing.assert_allclose(terminal.raw, raw)
        np.testing.assert_allclose(terminal.env._target_velocity, env._target_velocity)
        assert terminal.env._decisions == env._decisions
        assert restored["time_s"] == info["time_s"]
        bank["seeds"][0] = 10000
        with pytest.raises(ValueError, match="graines réservées"):
            TerminalCurriculum(bank, observe_deck_velocity=False)
    finally:
        terminal.close()
        env.close()

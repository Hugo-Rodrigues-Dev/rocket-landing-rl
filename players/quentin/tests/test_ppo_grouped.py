"""Vérifie la parité du protocole avec la géométrie de Quentin."""

import mujoco
import numpy as np
import pytest

from rocket_mathis.config import EnvConfig
from rocket_mathis.env import RocketLandingEnv
from rocket_quentin.ppo.grouped_env import GroupedEnv


@pytest.mark.parametrize("phase", [0, 1])
def test_same_sampled_starts_as_mathis(phase):
    config = EnvConfig(phase=phase)
    quentin, mathis = GroupedEnv(config), RocketLandingEnv(config)
    try:
        for env in (quentin, mathis):
            env.set_difficulty(0.6, mixed_band=0.1)
        for seed in (21, 22, 23):
            obs_q, _ = quentin.reset(seed=seed)
            obs_m, _ = mathis.reset(seed=seed)
            np.testing.assert_allclose(obs_q[:3], obs_m[:3], atol=1e-7)
            np.testing.assert_allclose(obs_q[6:21], obs_m[6:21], atol=1e-7)
            np.testing.assert_array_equal(quentin.data.qvel, mathis.data.qvel)
            assert quentin._start_difficulty == mathis._start_difficulty
            assert quentin.dt == mathis.dt == 0.1
        assert quentin.model.body_mass[quentin._body] == 1000
        assert quentin.model.body_ipos[quentin._body, 2] != mathis.model.body_ipos[mathis._body, 2]
    finally:
        quentin.close()
        mathis.close()


@pytest.fixture
def env():
    instance = GroupedEnv()
    instance.reset(seed=0)
    try:
        yield instance
    finally:
        instance.close()


def place_upright(env, height, vertical_speed=0.0, x=0.0):
    env.data.qpos[:7] = [x, 0, 1 + env._base_depth + height, 1, 0, 0, 0]
    env.data.qvel[:] = 0
    env.data.qvel[2] = vertical_speed
    mujoco.mj_forward(env.model, env.data)


def test_capsule_tips_use_the_one_centimeter_margin(env):
    place_upright(env, 0.011)
    assert not env._feet_on_deck().any()
    place_upright(env, 0.009)
    assert env.data.ncon == 0
    assert env._feet_on_deck().all()
    place_upright(env, 0.009, x=10)
    assert not env._feet_on_deck().any()


def test_first_real_contact_cuts_engine_until_reset(env):
    place_upright(env, 0.02, vertical_speed=-0.7)
    _, _, _, _, info = env.step(np.array([-0.5, 0, 0]))
    assert env._touched
    assert -2.0 < info["impact_speed"] < 0
    np.testing.assert_array_equal(env.data.xfrc_applied[env._body], 0)
    env.step(np.array([1, 0, 0]))
    np.testing.assert_array_equal(env.data.xfrc_applied[env._body], 0)
    env.reset(seed=0)
    env.step(np.array([1, 0, 0]))
    assert np.linalg.norm(env.data.xfrc_applied[env._body, :3]) > 0


@pytest.mark.parametrize(("touched", "limit"), [(False, 300), (True, 320)])
def test_timeout_is_terminated_at_the_matching_limit(env, touched, limit):
    env._touched = touched
    env._impact = {"impact_speed": -0.5} if touched else {}
    env._steps = limit - 2
    _, _, terminated, truncated, _ = env.step(np.zeros(3))
    assert not (terminated or truncated)
    _, _, terminated, truncated, info = env.step(np.zeros(3))
    assert terminated and not truncated
    assert info["outcome"] == "timeout"
    assert info["reward_terms"]["final"] == -100

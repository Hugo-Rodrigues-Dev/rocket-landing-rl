import numpy as np
import pytest

from rocket_quentin.common.env import RocketLandingEnv
from rocket_quentin.ppo.approach_env import ApproachEnv, heading_observation, reference_velocity


def test_cone_speeds_up_descent_after_recentering():
    offset = reference_velocity(np.array([12, 0, 15]))
    centered = reference_velocity(np.array([0, 0, 15]))
    assert offset[0] < 0
    assert centered[2] < offset[2] <= 0


def test_heading_observation_rotates_horizontal_inputs_but_keeps_altitude():
    raw = np.zeros(19)
    raw[:3] = [10, 0, 15]
    raw[3:6] = [2, 0, -1]
    raw[9:12] = [1, 0, 0]
    raw[12:15] = [0, 0, 1]
    forward = heading_observation(raw, 0.5, reference_velocity(raw[:3]))
    raw[9] = -1
    backwards = heading_observation(raw, 0.5, reference_velocity(raw[:3]))
    assert forward[0] == -backwards[0]
    assert forward[3] == -backwards[3]
    assert forward[2] == backwards[2]
    assert forward[-1] == backwards[-1] == 0.5


def test_approach_preserves_contract_start_and_keeps_engine_under_direct_control():
    raw = RocketLandingEnv(decision_interval=0.1)
    guided = ApproachEnv()
    try:
        raw.reset(seed=51)
        observation, _ = guided.reset(seed=51)
        assert guided.observation_space.contains(observation)
        np.testing.assert_array_equal(raw.data.qpos, guided.data.qpos)
        np.testing.assert_array_equal(raw.data.qvel, guided.data.qvel)

        raw._impact_speed = guided._impact_speed = 0.5
        raw.step([0.8, -0.2, 0.3])
        guided.step([0.8, -0.2, 0.3])
        np.testing.assert_array_equal(raw.data.qpos, guided.data.qpos)
        np.testing.assert_array_equal(raw.data.qvel, guided.data.qvel)
        np.testing.assert_array_equal(raw.thrust_force, guided.thrust_force)
        assert np.linalg.norm(guided.thrust_force) > 0
        assert guided.data.time == pytest.approx(0.1)
    finally:
        raw.close()
        guided.close()


def test_full_curriculum_samples_exact_contract_difficulty():
    env = ApproachEnv(1.0, mixed=True)
    try:
        actual = []
        for seed in range(50):
            env.reset(seed=seed)
            actual.append(env._episode_start_difficulty)
        assert any(level == 1.0 for level in actual)
        assert any(0 < level < 1.0 for level in actual)
    finally:
        env.close()


def test_approach_keeps_the_thirty_second_timeout():
    env = ApproachEnv()
    try:
        env.reset(seed=51, options={"vertical_demo": True})
        env.data.qvel[:] = 0
        for _ in range(299):
            _, _, terminated, truncated, _ = env.step([0, 0, 0])
            assert not (terminated or truncated)
        observation, reward, terminated, truncated, info = env.step([0, 0, 0])
        assert truncated and not terminated
        assert info["outcome"] == "timeout"
        assert info["episode_steps"] == 300
        assert env.data.time == pytest.approx(30.0)
        assert observation[-1] == pytest.approx(0.0)
        assert reward < -99
    finally:
        env.close()

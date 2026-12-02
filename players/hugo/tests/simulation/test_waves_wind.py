"""Vérifie les nouvelles perturbations, le RCS et le transfert PPO."""

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from stable_baselines3 import PPO

from rocket_hugo.simulation.phase3_4_env import (
    DRAG_FACTOR,
    MAX_GUST_M_S,
    MAX_MEAN_WIND_M_S,
    WAVE_AMPLITUDES,
    WaveBargeEnv,
    WindBargeEnv,
)
from rocket_hugo.training.direct_curriculum import DirectCurriculum
from rocket_hugo.training.train_direct import _resume_ppo, evaluate_model


@pytest.mark.parametrize("env_class", [WaveBargeEnv, WindBargeEnv])
def test_advanced_gymnasium_environment(env_class):
    env = env_class()
    check_env(env, skip_render_check=True)
    obs, info = env.reset(seed=7500)
    assert env.observation_space.contains(obs)
    assert env.action_space.shape == (6,)
    assert info["fuel_remaining_kg"] == 50
    _, _, _, _, info = env.step((-1, 0, 0, 0, 0, 1))
    assert info["fuel_remaining_kg"] == 50
    assert info["ignitions"] == 0
    assert np.linalg.norm(env.data.xfrc_applied[env._rocket, 3:]) == pytest.approx(100)


def test_wave_pose_and_speed_match_the_contract():
    env = WaveBargeEnv()
    env.reset(seed=7500)
    height = env._relative_position()[2] / env._deck_rotation()[2, 2]
    assert 80 <= height <= 120
    first = env.data.qpos[env._wave_pos[0]]
    for time in np.linspace(0, 40, 161):
        env.data.time = time
        env._set_wave_state()
        assert np.all(np.abs(env.data.qpos[env._wave_pos]) <= WAVE_AMPLITUDES)
    assert env.data.qpos[env._wave_pos[0]] == pytest.approx(first)


def test_velocity_at_deck_center_includes_heave():
    env = WaveBargeEnv()
    env.reset(seed=7500)
    env.data.qvel[:6] = 0.0
    env.data.qvel[env._barge_vel] = (2.0, -1.0)
    env.data.qvel[env._wave_vel] = (0.25, 0.02, -0.02)
    np.testing.assert_allclose(
        env._velocity_over_deck(env.data.site_xpos[env._deck_center]), (-2.0, 1.0, -0.25)
    )


def test_wind_phase_preserves_the_wave_and_barge_draws():
    waves, wind = WaveBargeEnv(), WindBargeEnv()
    wave_obs, _ = waves.reset(seed=7700)
    wind_obs, _ = wind.reset(seed=7700)
    np.testing.assert_array_equal(wave_obs, wind_obs[:-2])
    for _ in range(10):
        waves.step((-1, 0, 0, 0, 0, 0))
        wind.step((-1, 0, 0, 0, 0, 0))
    np.testing.assert_array_equal(waves._target_velocity, wind._target_velocity)
    np.testing.assert_array_equal(waves.data.qpos[waves._wave_pos], wind.data.qpos[wind._wave_pos])


def test_wind_is_bounded_and_drag_opposes_motion_in_air():
    env = WindBargeEnv()
    env.reset(seed=7700)
    assert np.linalg.norm(env._mean_wind) <= MAX_MEAN_WIND_M_S
    for _ in range(500):
        env._begin_decision()
        assert np.linalg.norm(env._gust) <= MAX_GUST_M_S + 1e-12
    env.data.qvel[:3] = env._wind + (3, 0, 4)
    env._apply_force(np.zeros(3))
    np.testing.assert_allclose(env.data.xfrc_applied[env._rocket, :3], -DRAG_FACTOR * 5 * np.array((3, 0, 4)))


@pytest.mark.parametrize("source_phase,target_phase", [(2, 3), (3, 4)])
def test_ppo_transfer_between_phases(tmp_path, source_phase, target_phase):
    source_env = DirectCurriculum(7, phase=source_phase)
    target_env = DirectCurriculum(7, phase=target_phase)
    original = PPO("MlpPolicy", source_env, device="cpu", seed=0, n_steps=32, batch_size=32)
    source = tmp_path / "source.zip"
    original.save(source)
    migrated = _resume_ppo(source, target_env)
    obs, _ = target_env.reset(seed=7500)
    old_obs = np.r_[obs[:15], obs[17]] if source_phase == 2 else obs[:-2]
    original_action, _ = original.predict(old_obs, deterministic=True)
    migrated_action, _ = migrated.predict(obs, deterministic=True)
    np.testing.assert_allclose(migrated_action[: len(original_action)], original_action, atol=1e-7)
    np.testing.assert_array_equal(migrated_action[len(original_action) :], 0)
    report = evaluate_model(migrated, 7, (7500,), phase=target_phase)
    assert report["episode_count"] == 1
    assert "mean_ignitions" in report

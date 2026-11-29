"""Vérifie l'actionneur carburant et la reprise du PPO existant."""

import numpy as np
import pytest
from stable_baselines3 import PPO

from rocket_hugo.direct_curriculum import DirectCurriculum
from rocket_hugo.phase1_env import MovingBargeEnv
from rocket_hugo.phase2_env import EXHAUST_SPEED_M_S, FuelBargeEnv
from rocket_hugo.train_direct import _resume_ppo
from rocket_hugo.vertical import CONTROL_DT_S, MAX_THRUST_N


# La barge et l'état initial restent identiques ; la masse et la jauge sont réinitialisées.
def test_phase2_preserves_phase1_start_and_refills():
    env = FuelBargeEnv()
    base, _ = MovingBargeEnv().reset(seed=7400)
    obs, info = env.reset(seed=7400)
    np.testing.assert_array_equal(obs[:-1], base)
    assert env.observation_space.contains(obs)
    assert obs[-1] == 1
    assert info["fuel_remaining_kg"] == 80
    assert env.model.body_mass[env._rocket] == 1080
    env.step((1, 0, 0))
    _, info = env.reset(seed=7400)
    assert info["fuel_remaining_kg"] == 80
    assert env.model.body_mass[env._rocket] == 1080


# Le moteur reste coupé sous 60 % et le carburant brûlé suit la poussée effectivement appliquée.
def test_thrust_threshold_and_burn():
    env = FuelBargeEnv()
    env.reset(seed=7400)
    _, _, _, _, info = env.step((0.19, 0, 0))
    assert info["thrust_n"] == 0
    assert info["fuel_remaining_kg"] == 80
    obs, _, _, _, info = env.step((0.2, 0, 0))
    expected = 80 - 0.6 * MAX_THRUST_N * CONTROL_DT_S / EXHAUST_SPEED_M_S
    assert info["thrust_n"] == pytest.approx(0.6 * MAX_THRUST_N)
    assert info["fuel_remaining_kg"] == pytest.approx(expected)
    assert env.model.body_mass[env._rocket] == pytest.approx(1000 + expected)
    assert obs[-1] == pytest.approx(expected / 80)
    assert env.data.time == pytest.approx(2 * CONTROL_DT_S)


# Simule une panne en cours de sous-pas avec un réservoir presque vide.
def test_empty_tank_stops_thrust_and_preserves_dry_mass():
    env = FuelBargeEnv()
    env.reset(seed=7400)
    env.fuel_kg = 0.001
    env._update_mass()
    obs, _, _, _, info = env.step((1, 0, 0))
    assert info["fuel_remaining_kg"] == 0
    assert obs[-1] == 0
    assert env.model.body_mass[env._rocket] == 1000
    assert info["thrust_n"] == 0
    assert not np.any(env.data.xfrc_applied[env._rocket])


# Le transfert ajoute une entrée au réseau sans modifier ses premières décisions.
@pytest.mark.parametrize("observe_velocity", [False, True])
def test_ppo_transfer_retains_its_actions(tmp_path, observe_velocity):
    original_env = DirectCurriculum(7, phase=1, observe_deck_velocity=observe_velocity)
    original = PPO("MlpPolicy", original_env, device="cpu", seed=0)
    source = tmp_path / "ppo-phase1.zip"
    original.save(source)
    fuel_env = DirectCurriculum(7, phase=2, observe_deck_velocity=observe_velocity)
    migrated = _resume_ppo(source, fuel_env)
    obs, _ = original_env.reset(seed=7400)
    fuel_obs, _ = fuel_env.reset(seed=7400)
    np.testing.assert_array_equal(obs, fuel_obs[:-1])
    np.testing.assert_allclose(
        migrated.predict(fuel_obs, deterministic=True)[0],
        original.predict(obs, deterministic=True)[0],
        atol=1e-7,
    )


# L'ajout des deux mesures de vitesse conserve d'abord la commande du PPO source.
def test_ppo_transfer_adds_deck_velocity_without_changing_its_initial_action(tmp_path):
    original_env = DirectCurriculum(7, phase=1)
    new_env = DirectCurriculum(7, phase=1, observe_deck_velocity=True)
    original = PPO("MlpPolicy", original_env, device="cpu", seed=0)
    path = tmp_path / "ppo-phase1.zip"
    original.save(path)
    migrated = _resume_ppo(path, new_env)
    options = {"moving_deck_start": True}
    obs, info = original_env.reset(seed=7400, options=options)
    new_obs, _ = new_env.reset(seed=7400, options=options)
    np.testing.assert_array_equal(new_obs[:-2], obs)
    assert np.linalg.norm(new_obs[-2:]) > 0
    assert np.linalg.norm(info["barge_velocity_m_s"]) >= 0.5
    np.testing.assert_allclose(
        migrated.predict(new_obs, deterministic=True)[0],
        original.predict(obs, deterministic=True)[0],
        atol=1e-7,
    )

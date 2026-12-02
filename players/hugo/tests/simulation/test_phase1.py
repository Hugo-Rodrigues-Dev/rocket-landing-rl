"""Vérifie le mouvement de phase 1 et les contacts dans le repère du pont."""

import mujoco
import numpy as np
import pytest

from rocket_hugo.simulation.env import RocketLandingEnv
from rocket_hugo.simulation.phase1_env import MAX_BARGE_ACCELERATION, MAX_BARGE_SPEED, MovingBargeEnv
from rocket_hugo.simulation.vertical import CONTROL_DT_S
from rocket_hugo.training.direct_curriculum import DirectCurriculum


# Le tirage de la fusée est identique en phase 0 et en phase 1 pour une même graine.
def test_phase1_preserves_seeded_rocket_start():
    phase0, _ = RocketLandingEnv().reset(seed=7300)
    phase1, info = MovingBargeEnv().reset(seed=7300)
    np.testing.assert_array_equal(phase0, phase1[:19])
    np.testing.assert_array_equal(phase1[19:], [0, 0])
    assert info["barge_xy_m"] == [0, 0]


# L'agitation aléatoire est rejouable et respecte les limites du contrat à chaque décision.
def test_barge_trajectory_is_seeded_and_bounded():
    first, second = MovingBargeEnv(), MovingBargeEnv()
    for env in (first, second):
        env.reset(seed=7300, options={"start": "vertical"})
        env.data.qvel[:6] = 0.0  # Vol stationnaire de diagnostic pour observer le pont longtemps.
    prev = np.zeros(2)
    for _ in range(400):
        outputs = [env.step((0, 0, 0)) for env in (first, second)]
        obs, _, terminated, truncated, info = outputs[0]
        assert not terminated and not truncated
        np.testing.assert_array_equal(obs, outputs[1][0])
        velocity = np.asarray(info["barge_velocity_m_s"])
        assert np.linalg.norm(velocity) <= MAX_BARGE_SPEED + 1e-12
        assert np.linalg.norm(velocity - prev) <= MAX_BARGE_ACCELERATION * CONTROL_DT_S + 1e-12
        np.testing.assert_allclose(obs[3:5] * 20, -velocity, atol=1e-6)
        prev = velocity
    assert np.linalg.norm(info["barge_xy_m"]) > 0.1


# Une fusée debout et moteur coupé suit le pont grâce aux forces de contact.
def test_friction_carries_a_rocket_on_the_moving_deck():
    env = MovingBargeEnv()
    env.reset(seed=7300)
    env.data.qpos[:7] = (0, 0, 6.355, 1, 0, 0, 0)
    env.data.qvel[:] = 0
    env._target_velocity[:] = (0.5, 0)
    # Exécute le moteur physique seul : un épisode ordinaire s'arrêterait après la pose.
    for _ in range(400):
        mujoco.mj_step1(env.model, env.data)
        env._advance_physics()
    mujoco.mj_forward(env.model, env.data)
    assert env.data.qvel[0] == pytest.approx(0.5, abs=0.1)
    assert np.linalg.norm(env._relative_position()[:2]) < 0.1


# L'exercice donne une vitesse à la barge et conserve la vitesse relative de départ.
def test_moving_deck_practice_preserves_relative_velocity():
    env = MovingBargeEnv()
    base, _ = env.reset(seed=42)
    practice, info = env.reset(seed=42, options={"moving_deck_start": True})
    assert 0.5 <= np.linalg.norm(info["barge_velocity_m_s"]) <= 1.5
    np.testing.assert_allclose(practice[:19], base[:19])
    _, info = env.reset(seed=42)
    assert info["barge_velocity_m_s"] == [0, 0]


# Le lot d'entraînement mélange les appuis proches et les approches complètes.
def test_practice_mixes_low_starts_and_full_approaches():
    env = DirectCurriculum(7, phase=1, braking=True, moving_deck_practice=True)
    starts = [env.reset(seed=seed)[1] for seed in range(12)]
    assert any(np.linalg.norm(start["barge_velocity_m_s"]) >= 0.5 for start in starts)
    assert any(start["barge_velocity_m_s"] == [0, 0] for start in starts)
    for _ in range(20):
        _, info = env.reset()
        if np.linalg.norm(info["barge_velocity_m_s"]) >= 0.5:
            assert 0.35 <= env.raw[2] * 100 <= 1.5
        else:
            assert 80 <= env.raw[2] * 100 <= 120

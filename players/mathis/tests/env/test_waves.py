"""Phase 3 : les vagues. Le pont monte, descend et bascule comme le contrat le décrit, sans à-coups,
et une fusée posée reste posée."""

import math

import mujoco
import numpy as np
import pytest

from rocket_mathis.env import RocketLandingEnv, decode
from rocket_mathis.env.config import EnvConfig, RewardConfig
from rocket_mathis.env.reward import contact_penalty, potential, touch_quality
from rocket_mathis.sim.scene import BASE_DEPTH, DECK_TOP_Z

OFF = np.array([-1.0, 0, 0, 0, 0, 0])  # moteur et RCS éteints


def deck_state(env):
    """(hauteur du centre du pont, inclinaison du pont en degrés)."""
    normal = env.data.xmat[env.barge.body].reshape(3, 3)[:, 2]
    return env.barge.deck_center(env.data)[2], math.degrees(math.acos(np.clip(normal[2], -1, 1)))


def test_waves_follow_the_contract():
    """± 0,5 m en 8 s, ± 2,1° en roulis et en tangage (3° au plus, périodes de 6 à 10 s), phases au hasard."""
    env = RocketLandingEnv(EnvConfig(phase=3))
    env.reset(seed=1)
    amplitude, omega, _ = env.barge.waves.T
    assert amplitude == pytest.approx([0.5, math.radians(2.1), math.radians(2.1)])
    assert 2 * np.pi / omega[0] == pytest.approx(8.0)
    assert all(6.0 <= 2 * np.pi / w <= 10.0 for w in omega[1:])

    heights, tilts = [], []
    for _ in range(200):  # 20 s, la fusée tombe loin du pont
        env.step(OFF)
        env.data.qpos[2] = 150.0  # garde la fusée en l'air : on n'observe que le pont
        env.data.qvel[:3] = 0.0
        height, tilt = deck_state(env)
        heights.append(height - DECK_TOP_Z)
        tilts.append(tilt)
    assert max(heights) == pytest.approx(0.5, abs=0.02) and min(heights) == pytest.approx(-0.5, abs=0.02)
    assert max(tilts) <= 3.0 + 0.05  # roulis et tangage combinés : 3° au plus (contrat)
    assert max(tilts) > 2.5


def test_phases_are_random():
    env = RocketLandingEnv(EnvConfig(phase=3))
    starts = []
    for seed in range(5):
        env.reset(seed=seed)
        starts.append(env.barge.waves[:, 2].copy())
    assert np.ptp(np.array(starts), axis=0).min() > 1.0


def test_deck_moves_smoothly():
    """Les actionneurs font suivre la vague au pont sans jamais réimposer sa position."""
    env = RocketLandingEnv(EnvConfig(phase=3))
    env.reset(seed=2)
    for _ in range(200):
        env.step(OFF)
        env.data.qpos[2] = 150.0  # fusée gardée en l'air
        env.data.qvel[:3] = 0.0
        simulated = env.data.qpos[env.barge.wave_qpos].copy()
        exact, _, _ = env.barge.wave_motion(env.data.time)
        assert simulated == pytest.approx(exact, abs=2e-3)  # 1 mm, 0,1°


def test_rocket_resting_on_a_rolling_deck_stays_landed():
    """Posée au centre d'un pont qui bascule : vitesse relative au pont nulle, issue « posée »."""
    env = RocketLandingEnv(EnvConfig(phase=3))
    env.reset(seed=4)
    # alignée sur le pont incliné, 3 cm au-dessus, avec la vitesse du pont
    rot = env.data.xmat[env.barge.body].reshape(3, 3)
    qpos, qvel = env.data.qpos.copy(), env.data.qvel.copy()
    qpos[:3] = env.barge.deck_center(env.data) + rot[:, 2] * (0.03 + BASE_DEPTH)
    qpos[3:7] = env.data.xquat[env.barge.body]
    qvel[:2], qvel[2], qvel[3:6] = (
        env.data.qvel[env.barge.drift_dofs],
        env.data.qvel[env.barge.wave_dofs.start],
        0.0,
    )
    env.set_state(qpos, qvel)
    mujoco.mj_forward(env.model, env.data)
    outcomes = set()
    for _ in range(40):
        obs, _, terminated, _, info = env.step(OFF)
        outcomes.add(info["outcome"])
        if terminated:
            break
    assert info["outcome"] == "landed", outcomes
    assert abs(info["impact_speed"]) < 1.0


def test_relative_velocity_is_zero_for_a_point_fixed_to_the_deck():
    """La vitesse relative au pont tient compte de sa montée et de sa rotation."""
    env = RocketLandingEnv(EnvConfig(phase=3))
    env.reset(seed=5)
    for _ in range(30):
        env.step(OFF)
        env.data.qpos[2] = 150.0
    mujoco.mj_forward(env.model, env.data)  # positions à jour (après un pas, elles ont un sous-pas de retard)
    # fusée « collée » au pont : sa base au coin du pont, avec la vitesse de ce point du pont
    corner_local = np.array([5.0, -5.0, DECK_TOP_Z])
    rot = env.data.xmat[env.barge.body].reshape(3, 3)
    corner = env.data.xpos[env.barge.body] + rot @ corner_local
    omega = env.barge.angular_velocity(env.data)
    pivot = env.barge.deck_center(env.data)
    v_corner = np.zeros(3)
    v_corner[:2] = env.data.qvel[env.barge.drift_dofs]
    v_corner[2] = env.data.qvel[env.barge.wave_dofs.start]
    v_corner += np.cross(omega, corner - pivot)
    qpos, qvel = env.data.qpos.copy(), env.data.qvel.copy()
    qpos[:3] = corner + [0.0, 0.0, BASE_DEPTH]
    qpos[3:7] = [1, 0, 0, 0]
    qvel[:3], qvel[3:6] = v_corner, 0.0
    env.set_state(qpos, qvel)
    mujoco.mj_forward(env.model, env.data)
    assert np.linalg.norm(env.sensors.relative_velocity(env.data)) < 1e-6
    assert np.linalg.norm(v_corner) > 0.05  # le coin du pont bouge vraiment


def test_observation_sees_the_deck():
    env = RocketLandingEnv(EnvConfig(phase=3))
    obs, _ = env.reset(seed=6)
    assert obs.shape == (33,) and env.observation_space.shape == (33,)
    values = decode(obs)
    assert np.linalg.norm(values["deck_tilt"]) <= math.sin(math.radians(4.3))
    assert abs(values["deck_heave_velocity"][0]) <= 0.5 * 2 * np.pi / 8 + 1e-6
    assert RocketLandingEnv(EnvConfig(phase=2)).observation_space.shape == (28,)  # le pont en plus


CONTACT = {"w_deck_tilt": 20.0, "w_deck_omega": 5.0, "w_drift": 2.0, "w_touch": 15.0}


def test_contact_terms_are_off_by_default():
    """Sans réglage, la récompense est celle des étapes précédentes ; loin du pont, les termes de
    contact ne changent rien."""
    assert not any(getattr(EnvConfig().reward, k) for k in CONTACT)
    env, with_terms = (
        RocketLandingEnv(EnvConfig(phase=3)),
        RocketLandingEnv(EnvConfig(phase=3, reward=RewardConfig(**CONTACT))),
    )
    env.reset(seed=3)
    with_terms.reset(seed=3)
    np.testing.assert_allclose(
        potential(with_terms.config, with_terms.measure(), with_terms.deck_relative),
        potential(env.config, env.measure(), env.deck_relative),
    )


def test_contact_penalty_grows_near_the_deck_when_tilted_or_sliding():
    env = RocketLandingEnv(EnvConfig(phase=3, reward=RewardConfig(**CONTACT)))
    env.reset(seed=4)
    rot = env.data.xmat[env.barge.body].reshape(3, 3)

    def penalty(height, tilt_rad=0.0, slide=0.0):
        qpos, qvel = env.data.qpos.copy(), env.data.qvel.copy()
        qpos[:3] = env.barge.deck_center(env.data) + rot[:, 2] * (height + BASE_DEPTH)
        quat = np.zeros(4)
        mujoco.mju_mulQuat(
            quat, env.data.xquat[env.barge.body], [math.cos(tilt_rad / 2), math.sin(tilt_rad / 2), 0, 0]
        )
        qpos[3:7] = quat
        qvel[:2] = env.data.qvel[env.barge.drift_dofs] + [slide, 0.0]
        qvel[2], qvel[3:6] = env.data.qvel[env.barge.wave_dofs.start], 0.0
        env.set_state(qpos, qvel)
        mujoco.mj_forward(env.model, env.data)
        return contact_penalty(env.config, env.measure(), env.deck_relative)

    assert penalty(10.0, 0.1, 1.0) == 0.0  # au-dessus de 5 m : rien
    aligned = penalty(1.0)
    assert aligned < 0.6  # aligné, sans glisser : seule la rotation du pont (≤ 0,06 rad/s) compte
    assert penalty(1.0, tilt_rad=math.radians(5)) > aligned + 1.0
    assert penalty(1.0, slide=1.0) > aligned + 1.0


def test_touch_quality():
    impact = {"impact_lateral_speed": 0.0, "impact_deck_tilt_deg": 0.0, "impact_speed": 0.0}
    assert touch_quality(impact) == 1.0
    impact = {"impact_lateral_speed": 0.5, "impact_deck_tilt_deg": 2.5, "impact_speed": -1.0}
    assert touch_quality(impact) == pytest.approx(0.125)
    impact = {"impact_lateral_speed": 1.5, "impact_deck_tilt_deg": 0.0, "impact_speed": 0.0}
    assert touch_quality(impact) == 0.0


def test_touch_bonus_is_paid_once_at_first_contact():
    env = RocketLandingEnv(EnvConfig(phase=3, reward=RewardConfig(**CONTACT)))
    env.reset(seed=4)
    rot = env.data.xmat[env.barge.body].reshape(3, 3)
    qpos, qvel = env.data.qpos.copy(), env.data.qvel.copy()
    qpos[:3] = env.barge.deck_center(env.data) + rot[:, 2] * (0.03 + BASE_DEPTH)
    qpos[3:7] = env.data.xquat[env.barge.body]
    qvel[:2], qvel[2], qvel[3:6] = (
        env.data.qvel[env.barge.drift_dofs],
        env.data.qvel[env.barge.wave_dofs.start],
        0.0,
    )
    env.set_state(qpos, qvel)
    mujoco.mj_forward(env.model, env.data)
    finals = []
    for _ in range(40):
        _, _, terminated, _, info = env.step(OFF)
        finals.append(info["reward_terms"]["final"])
        if terminated:
            break
    assert finals[0] > 8.0  # toucher presque parfait (lâchée de 3 cm, soit ~0,8 m/s au contact)
    assert "impact_lateral_speed" in info and "impact_deck_tilt_deg" in info

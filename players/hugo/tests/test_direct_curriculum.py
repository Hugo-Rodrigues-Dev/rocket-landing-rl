"""Vérifie le pilotage direct et l'indépendance des départs officiels."""

import numpy as np

from rocket_hugo.direct_curriculum import (
    APPROACH_LEVELS,
    BRAKING_LEVELS,
    CURRICULUM_SEEDS,
    GIMBAL_FRACTION,
    LEVELS,
    REFERENCE_GAMMA,
    REFERENCE_LEVELS,
    DirectCurriculum,
    approach_reward,
    attitude_cost,
    direct_observation,
    landing_potential,
)
from rocket_hugo.env import RocketLandingEnv
from rocket_hugo.phases import OFFICIAL_SEEDS


# À vitesse verticale égale, le recentrage doit rapporter plus qu'une dérive vers l'extérieur.
def test_approach_reward_favors_centering():
    observation, _ = RocketLandingEnv().reset(options={"start": "vertical"})
    observation[0] = 0.04
    observation[5] = -9 / 20
    towards = observation.copy()
    towards[0], towards[3] = 0.039, -1.8 / 20
    away = observation.copy()
    away[0], away[3] = 0.041, 1.8 / 20
    assert approach_reward(observation, towards) > approach_reward(observation, away)


# Une légère inclinaison coûte peu. Basculer fort ou tourner vite coûte davantage.
def test_attitude_cost_penalizes_tilt_and_rotation():
    env = RocketLandingEnv()
    observation, _ = env.reset(options={"start": "vertical"})
    upright = attitude_cost(observation)
    observation[11] = np.cos(np.deg2rad(10.0))
    slight_tilt = attitude_cost(observation)
    observation[11] = np.cos(np.deg2rad(45.0))
    assert upright < slight_tilt < attitude_cost(observation)
    observation[11] = 1
    observation[12] = 0.25
    assert attitude_cost(observation) > slight_tilt


# Le dernier palier reproduit exactement la physique et le départ du contrat.
def test_final_level_preserves_contract_start():
    reference = RocketLandingEnv()
    env = DirectCurriculum(len(LEVELS) - 1)
    expected, _ = reference.reset(seed=CURRICULUM_SEEDS.start)
    observation, _ = env.reset(seed=CURRICULUM_SEEDS.start)
    np.testing.assert_array_equal(env.raw, expected)
    np.testing.assert_array_equal(observation, direct_observation(expected))
    assert env.observation_space.contains(observation)
    approach_env = DirectCurriculum(len(APPROACH_LEVELS) - 1, approach=True)
    approach_env.reset(seed=CURRICULUM_SEEDS.start)
    np.testing.assert_array_equal(approach_env.raw, expected)
    braking_env = DirectCurriculum(len(BRAKING_LEVELS) - 1, braking=True)
    braking_env.reset(seed=CURRICULUM_SEEDS.start)
    np.testing.assert_array_equal(braking_env.raw, expected)
    reference_env = DirectCurriculum(len(REFERENCE_LEVELS) - 1, reference=True)
    reference_env.reset(seed=CURRICULUM_SEEDS.start)
    np.testing.assert_array_equal(reference_env.raw, expected)
    assert set(CURRICULUM_SEEDS).isdisjoint(OFFICIAL_SEEDS)


# La fusée répond à la commande du réseau, avec seulement un facteur constant sur la tuyère.
def test_three_direct_actions_reach_mujoco():
    reference = RocketLandingEnv()
    env = DirectCurriculum(len(LEVELS) - 1)
    reference.reset(seed=CURRICULUM_SEEDS.start)
    env.reset(seed=CURRICULUM_SEEDS.start)
    thrust, x, y = 0.25, -0.5, 0.75
    expected, _, expected_end, expected_limit, expected_info = reference.step(
        (thrust, x * GIMBAL_FRACTION, y * GIMBAL_FRACTION)
    )
    actual, _, ended, limited, info = env.step((thrust, x, y))
    np.testing.assert_array_equal(actual, direct_observation(expected))
    peak = info.pop("peak_tilt_deg")
    assert peak >= reference._tilt_deg() - 1e-3
    assert (ended, limited, info) == (expected_end, expected_limit, expected_info)


# Le guidage mesure le progrès entre deux états. Une sortie de zone garde un coût terminal.
def test_reference_reward_keeps_potential_at_end():
    env = DirectCurriculum(0, reference=True)
    env.reset(seed=CURRICULUM_SEEDS.start, options={"start": "vertical"})
    while True:
        previous = landing_potential(env.raw)
        _, reward, terminated, truncated, info = env.step((-1, 0, 0))
        if terminated or truncated:
            break
    assert info["outcome"] == "hard_landing"
    expected = REFERENCE_GAMMA * landing_potential(env.raw) - previous - 0.1 - 100
    np.testing.assert_allclose(reward, expected)

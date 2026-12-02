"""Le vent de la phase 4 : tirage, rafales bornées, traînée du contrat, effet sur la fusée."""

import numpy as np
import pytest

from rocket_mathis.env import EnvConfig, RocketLandingEnv
from rocket_mathis.sim.wind import AIR_DENSITY


@pytest.mark.parametrize("phase", [0, 2, 3])
def test_no_wind_before_phase_4(phase):
    env = RocketLandingEnv(EnvConfig(phase=phase))
    env.reset(seed=0)
    env.step(env.action_space.sample() * 0)
    assert not env.wind.velocity.any()
    assert not env.data.xfrc_applied.any()


def test_wind_is_drawn_within_the_contract():
    env = RocketLandingEnv(EnvConfig(phase=4))
    means = []
    for seed in range(50):
        env.reset(seed=seed)
        means.append(np.linalg.norm(env.wind.mean))
        for _ in range(50):
            env.wind.update(env.config, env.np_random, 0.1)
            assert np.linalg.norm(env.wind.gust) <= 3.0 + 1e-9
    assert 0.0 <= min(means) and max(means) <= 8.0
    assert max(means) > 6.0  # toute la plage est tirée


def test_drag_follows_the_contract():
    """½ ρ C_d A v², dans le sens du vent vu par la fusée ; nulle si elle va comme le vent."""
    env = RocketLandingEnv(EnvConfig(phase=4))
    env.reset(seed=0)
    env.wind.mean, env.wind.gust = np.array([6.0, 0.0]), np.array([0.0, 0.0])
    force = env.wind.drag(env.config, np.array([-2.0, 0.0, -10.0]))  # la vitesse verticale ne compte pas
    np.testing.assert_allclose(force, [0.5 * AIR_DENSITY * 1.0 * 10.0 * 8.0**2, 0.0])
    assert not env.wind.drag(env.config, np.array([6.0, 0.0, 0.0])).any()


def test_wind_pushes_a_falling_rocket():
    """Moteur éteint, la fusée prend la vitesse du vent."""
    env = RocketLandingEnv(EnvConfig(phase=4))
    env.reset(seed=0)
    env.wind.mean, env.wind.gust = np.array([8.0, 0.0]), np.zeros(2)
    env.config = env.config.with_overrides(["wind.gust=0"])
    start = env.data.qvel[:2].copy()
    for _ in range(10):
        env.step(np.array([-1.0, 0, 0, 0, 0, 0]))
    assert env.data.qvel[0] - start[0] > 0.3  # ~0,7 m/s² pendant 1 s, moins en prenant de la vitesse
    assert abs(env.data.qvel[1]) < abs(start[1])  # sans vent en y, la traînée freine la dérive en y


def test_wind_grows_with_the_curriculum():
    easy = EnvConfig(phase=4).at_difficulty(0.0)
    assert easy.wind.mean_speed == (0.0, 0.0) and easy.wind.gust == 0.0
    assert EnvConfig(phase=4).at_difficulty(1.0).wind == EnvConfig(phase=4).wind
    assert EnvConfig(phase=4).at_difficulty(0.0).contract().wind == EnvConfig(phase=4).wind

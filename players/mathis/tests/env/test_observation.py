"""Observation v2 : tailles par phase, valeurs physiques, nouvelles mesures, anciennes versions."""

from pathlib import Path

import numpy as np
import pytest

from rocket_mathis.env import LAYOUTS, RocketLandingEnv, decode
from rocket_mathis.env.config import EnvConfig
from rocket_mathis.env.observation import encode, layout_of_size

from .test_env import place

MODELS = Path(__file__).parents[2] / "models"


@pytest.mark.parametrize(("phase", "size"), [(0, 23), (1, 23), (2, 28), (3, 33), (4, 33)])
def test_sizes_by_phase(phase, size):
    env = RocketLandingEnv(EnvConfig(phase=phase))
    obs, _ = env.reset(seed=0)
    assert obs.shape == (size,) == env.observation_space.shape
    assert layout_of_size(size).name == "v2"


def test_phase_blocks_come_in_order():
    """Les champs d'une phase sont après ceux des phases précédentes : un modèle de phase 2 lit
    les 28 premières valeurs de la phase 3, celles qu'il a apprises."""
    fields = LAYOUTS["v2"].fields
    flight = ("position_xy", "altitude_log", "velocity", "z_axis", "angular_velocity", "acceleration")
    flight += ("ignition", "barge_velocity", "time_left", "last_action")
    assert max(fields[f][0].stop for f in flight) == 23
    assert {f for f in fields if fields[f][0].start >= 23 and fields[f][0].stop <= 28} == {
        "fuel",
        "engine_on",
        "last_rcs",
    }
    assert (
        min(fields[f][0].start for f in ("deck_tilt", "deck_heave_velocity", "deck_angular_velocity")) == 28
    )


@pytest.mark.parametrize("seed", range(5))
def test_physical_values_match_v1(seed):
    """Les valeurs que lisent les PD (position, axes, vitesses) sont les mêmes qu'en v1 : l'axe x se
    déduit de l'axe z, l'altitude de son échelle log."""
    v1, v2 = (RocketLandingEnv(EnvConfig(phase=3, observation=v)) for v in ("v1", "v2"))
    a, b = decode(v1.reset(seed=seed)[0]), decode(v2.reset(seed=seed)[0])
    for name in ("position", "velocity", "x_axis", "z_axis", "angular_velocity", "deck_tilt"):
        np.testing.assert_allclose(b[name], a[name], atol=2e-4, err_msg=name)


def test_accelerometer():
    """0 en chute libre ; moteur à fond, la poussée divisée par la masse, le long de l'axe."""
    env = RocketLandingEnv(EnvConfig(phase=2))
    place(env, base_height=60.0)
    obs, *_ = env.step(np.array([-1.0, 0, 0, 0, 0, 0]))
    np.testing.assert_allclose(decode(obs)["acceleration"], 0.0, atol=0.05)
    obs, *_ = env.step(np.array([1.0, 0, 0, 0, 0, 0]))
    mass = 1000.0 + env.config.fuel.mass  # à vide, plus le réservoir plein (à 0,4 kg près)
    np.testing.assert_allclose(decode(obs)["acceleration"], [0, 0, 19_620 / mass], rtol=0.02, atol=0.1)


def test_last_action_and_engine_state():
    env = RocketLandingEnv(EnvConfig(phase=2))
    obs, _ = env.reset(seed=0)
    o = decode(obs)
    assert not o["last_action"].any() and not o["last_rcs"].any() and o["engine_on"][0] == 0.0
    action = np.array([0.5, 0.2, -0.3, 0.1, 0.0, -1.0])
    o = decode(env.step(action)[0])
    np.testing.assert_allclose(np.r_[o["last_action"], o["last_rcs"]], action, atol=1e-6)
    assert o["engine_on"][0] == 1.0
    assert decode(env.step(-np.ones(6))[0])["engine_on"][0] == 0.0


def test_ignition_features():
    """Plus la fusée est basse à la même vitesse, plus il faut de poussée pour s'arrêter ; loin de
    l'axe, la marge latérale demande d'allumer plus tôt."""
    env = RocketLandingEnv(EnvConfig(phase=2))

    def ignition(**start):
        place(env, **start)
        return decode(encode(env.config, env.measure()))["ignition"]

    throttles = [ignition(base_height=h, vz=-20.0)[0] for h in (80.0, 40.0, 20.0)]
    assert throttles[0] < throttles[1] < throttles[2]
    assert ignition(base_height=60.0, vz=-10.0, x=25.0)[1] > ignition(base_height=60.0, vz=-10.0)[1]


def test_old_models_play_with_their_observation():
    """Les modèles d'avant l'étape 16 se rejouent avec l'observation v1, choisie d'après le modèle."""
    from rocket_mathis.evaluation.evaluate import evaluate
    from rocket_mathis.evaluation.policies import load_policy, policy_config

    path = str(MODELS / "ppo-separe-phase2.zip")
    config = policy_config(path, EnvConfig(phase=3))
    assert config.observation == "v1"
    result = evaluate(load_policy(path, config), config, range(10_000, 10_010), batch=True)
    assert result["success_rate"] >= 0.9
    with pytest.raises(SystemExit, match="observation v1"):
        load_policy(path, EnvConfig(phase=3))


def test_pd_flies_the_same_with_every_version():
    """Les PD lisent des valeurs physiques : mêmes vols, quelle que soit la version de l'observation."""
    from rocket_mathis.control import SingleBurnController

    outcomes = {}
    for version in ("v1", "v2"):
        config = EnvConfig(phase=3, observation=version)
        env = RocketLandingEnv(config)
        flights = []
        for seed in range(10_000, 10_005):
            pd, (obs, _), done = SingleBurnController(config), env.reset(seed=seed), False
            while not done:
                obs, _, terminated, truncated, info = env.step(pd(obs))
                done = terminated or truncated
            flights.append((info["outcome"], round(float(env.data.qpos[0]), 2)))
        outcomes[version] = flights
    assert outcomes["v1"] == outcomes["v2"]

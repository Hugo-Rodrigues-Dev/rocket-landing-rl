"""Vérifications de la récompense et du contrôleur PD de référence."""

import numpy as np
import pytest

from rocket_mathis.control import PDController, SingleBurnController
from rocket_mathis.env import RocketLandingEnv
from rocket_mathis.env.config import EnvConfig
from rocket_mathis.env.reward import potential
from rocket_mathis.evaluation.evaluate import evaluate
from rocket_mathis.evaluation.policies import random_policy

from .test_env import OFF, place, run


@pytest.fixture
def env():
    e = RocketLandingEnv()
    yield e
    e.close()


def test_landing_is_rewarded(env):
    place(env, base_height=0.02)
    _, _, _, info = run(env, OFF)
    assert info["outcome"] == "landed"
    assert 100.0 <= info["reward_terms"]["final"] <= 150.0


def test_failure_is_penalized(env):
    place(env, base_height=0.5, vz=-4.0)
    _, _, _, info = run(env, OFF)
    assert info["outcome"] == "hard_landing"
    assert -100.0 <= info["reward_terms"]["final"] < -50.0  # gradué selon la vitesse


def test_shaping_telescopes(env):
    """Σ γ^t · guidage = γ^T·Φ(s_T) − Φ(s0) : seul compte l'état de fin, pas le chemin."""
    gamma = env.config.reward.gamma
    pd = PDController()
    obs, _ = env.reset(seed=4)
    phi0 = env._phi  # Φ(s0)
    total, t, done = 0.0, 0, False
    while not done:
        obs, _, terminated, truncated, info = env.step(pd(obs))
        total += gamma**t * info["reward_terms"]["shaping"]
        t += 1
        done = terminated or truncated
    assert terminated
    assert total == pytest.approx(gamma**t * env._phi - phi0, rel=1e-9)


def test_pd_controller_beats_random():
    seeds = range(10)
    pd = evaluate(PDController(), EnvConfig(phase=0), seeds)
    rnd = evaluate(random_policy(EnvConfig(phase=0)), EnvConfig(phase=0), seeds)
    assert pd["success_rate"] >= 0.9
    assert rnd["success_rate"] == 0.0
    assert pd["return_mean"] > rnd["return_mean"] + 100
    assert np.abs(pd["impact_speed_mean"]) < 2.0


@pytest.mark.parametrize("vz, expected", [(-3.0, (-75, -55)), (-12.0, (-100, -100))])
def test_hard_landing_is_graded(env, vz, expected):
    """Toucher un peu trop vite coûte moins que s'écraser : l'agent voit qu'il s'approche.

    Depuis 0,3 m, la gravité ajoute environ 0,9 m/s avant le contact."""
    place(env, base_height=0.3, vz=vz)
    _, _, _, info = run(env, OFF)
    assert info["outcome"] in {"hard_landing", "crash"}
    assert expected[0] <= info["reward_terms"]["final"] <= expected[1]


def test_shaping_follows_reference_velocity(env):
    """À 50 m, descendre à v_ref (−12,5 m/s) vaut mieux que flotter ou tomber à −25 m/s."""

    def phi(vz):
        place(env, base_height=50.0, vz=vz)
        return potential(env.config, env.measure(), env.deck_relative)

    assert phi(-12.5) > phi(0.0) and phi(-12.5) > phi(-25.0)


def test_config_overrides():
    c = EnvConfig().with_overrides(["gamma=0.99", "altitude=10,20", "phase=1"])
    assert (c.reward.gamma, c.start.altitude, c.phase) == (0.99, (10.0, 20.0), 1)
    with pytest.raises(KeyError):
        EnvConfig().with_overrides(["inconnu=1"])
    with pytest.raises(ValueError):
        EnvConfig().with_overrides(["altitude=50"])  # un intervalle attend deux valeurs


def test_contract_keeps_task_and_agent_choices():
    """L'évaluation finale garde la tâche du contrat et les seuls choix de l'agent."""
    c = EnvConfig(phase=1).with_overrides(["gamma=0.99", "w_vel=0", "altitude=5,10", "max_time=60"])
    contract = c.contract()
    assert (contract.reward.gamma, contract.reward.w_vel, contract.phase) == (0.99, 0.0, 1)
    assert (
        contract.start.altitude == EnvConfig().start.altitude
        and contract.end.max_time == EnvConfig().end.max_time
    )


def test_approach_cone_slows_descent_off_axis():
    """Loin de l'axe et bas, la vitesse de référence ne descend plus : il faut se recentrer."""
    c = EnvConfig()
    on_axis = c.reference_velocity(np.array([0.0, 0.0, 20.0]))
    off_axis = c.reference_velocity(np.array([25.0, 0.0, 20.0]))
    assert on_axis[2] == pytest.approx(-5.0)
    assert off_axis[2] == 0.0 and off_axis[0] < 0  # cap vers le pont, sans descendre
    no_cone = c.with_overrides(["guidance.cone_slope=0"]).reference_velocity(np.array([25.0, 0.0, 20.0]))
    assert no_cone[2] == pytest.approx(-5.0)


def test_braking_profile_only_from_phase_2():
    """Phase 2 : décélération constante, v = √(v_min² + 2·a·h) ; phases 0-1 : profil linéaire inchangé."""
    on_axis = np.array([0.0, 0.0, 20.0])
    assert EnvConfig(phase=0).reference_velocity(on_axis)[2] == pytest.approx(-5.0)
    c = EnvConfig(phase=2)
    assert c.reference_velocity(on_axis)[2] == pytest.approx(-np.sqrt(0.6**2 + 2 * 2.5 * 20))
    assert c.reference_velocity(np.zeros(3))[2] == pytest.approx(-0.6)  # touche à v_min
    assert c.reference_velocity(np.array([0.0, 0.0, 200.0]))[2] == -15.0  # plafond
    linear = c.with_overrides(["guidance.braking_accel=0"]).reference_velocity(on_axis)[2]
    assert linear == pytest.approx(-5.0)


def test_pd_lands_in_phase_2_with_fuel_left():
    """Le PD à impulsions se pose avec 80 kg (contrat actuel) : l'environnement est faisable."""
    config = EnvConfig(phase=2).with_overrides(["fuel.mass=80"])
    pd = evaluate(PDController(config), config, range(10))
    assert pd["success_rate"] >= 0.9
    assert pd["fuel_remaining_mean_kg"] > 10.0


def test_single_burn_lands_with_one_ignition():
    """Le PD à un seul allumage se pose sans jamais rallumer, comme le landing burn d'un booster."""
    config = EnvConfig(phase=2)
    burn = evaluate(SingleBurnController(config), config, range(10_000, 10_010))
    assert burn["success_rate"] >= 0.8
    assert burn["ignitions_mean"] == 1.0


def test_flights_played_in_batch_match_one_by_one():
    """Jouer les vols en lot (évaluations de l'entraînement) donne les mêmes résultats qu'un par un."""
    from rocket_mathis.evaluation.evaluate import evaluate
    from rocket_mathis.evaluation.policies import batched

    pd, seeds = PDController(), range(10_000, 10_012)  # en phases 0 et 1, le PD n'a pas d'état
    one_by_one = evaluate(pd, EnvConfig(phase=1), seeds)
    in_batch = evaluate(batched(pd), EnvConfig(phase=1), seeds, batch=True)
    assert in_batch == one_by_one


def test_efficiency_bonus_only_when_landed():
    """Vol court et stabilisation rapide : bonus de 0 à leur poids, versés seulement si posée."""
    from rocket_mathis.env.reward import efficiency_bonus

    config = EnvConfig().with_overrides(["w_quick=10", "w_settle=10"])
    assert efficiency_bonus(config, 6.0, 0.0) == pytest.approx(20.0)
    assert efficiency_bonus(config, 10.0, 1.5) == pytest.approx(5.0 + 5.0)
    assert efficiency_bonus(config, 20.0, 5.0) == 0.0
    assert efficiency_bonus(EnvConfig(), 6.0, 0.0) == 0.0  # sans poids : rien ne change

    for weights, bonus in ((["w_quick=0", "w_settle=0"], 0.0), (["w_quick=10", "w_settle=10"], None)):
        env = RocketLandingEnv(EnvConfig().with_overrides(weights))
        place(env, base_height=0.02)
        _, _, _, info = run(env, OFF)
        expected = (
            bonus
            if bonus is not None
            else efficiency_bonus(env.config, info["touchdown_time"], info["settle_time"])
        )
        plain = RocketLandingEnv()
        place(plain, base_height=0.02)
        reference = run(plain, OFF)[3]["reward_terms"]["final"]
        assert info["reward_terms"]["final"] == pytest.approx(reference + expected)
        assert expected > 0 or bonus == 0.0

    env = RocketLandingEnv(EnvConfig().with_overrides(["w_quick=10", "w_settle=10"]))
    place(env, base_height=0.5, vz=-4.0)
    assert run(env, OFF)[3]["reward_terms"]["final"] < -50.0  # échec : aucun bonus

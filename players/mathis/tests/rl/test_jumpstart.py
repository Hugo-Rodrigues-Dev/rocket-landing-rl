"""Jump start : le PD pilote le début des épisodes d'entraînement, de moins en moins."""

import numpy as np
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from rocket_mathis.env import RocketLandingEnv, decode
from rocket_mathis.env.config import EnvConfig
from rocket_mathis.rl.jumpstart import CEILING, FLOOR, JumpStart


def make(phase=3):
    return JumpStart(RocketLandingEnv(EnvConfig(phase=phase)))


def test_guide_flies_down_to_the_handover_altitude():
    env = make()
    env.set_difficulty(0.0)
    guided, altitudes = [], []
    for seed in range(20):
        obs, info = env.reset(seed=seed)
        guided.append(info["guided_steps"])
        altitudes.append(decode(obs)["position"][2])
    assert max(guided) > 50  # le guide pilote parfois l'essentiel du vol
    assert min(altitudes) >= FLOOR - 2.0  # la passation se fait au-dessus du plancher (à un pas près)
    assert info["start_difficulty"] == 0.0


def test_no_guide_at_full_difficulty_and_contract_starts():
    env = make()
    env.set_difficulty(1.0)
    for seed in range(10):
        obs, info = env.reset(seed=seed)
        assert info["guided_steps"] == 0
        assert decode(obs)["position"][2] >= 80.0 - 1e-3  # départ du contrat, inchangé
        assert env.handover_altitude(1.0, np.random.default_rng(seed)) == CEILING


def test_same_seed_same_handover():
    env = make()
    env.set_difficulty(0.3, mixed_band=0.1)
    first = env.reset(seed=7)[0]
    np.testing.assert_array_equal(env.reset(seed=7)[0], first)


def test_curriculum_reaches_the_wrapper_through_the_vec_env():
    """CurriculumCallback appelle env_method("set_difficulty") : c'est l'enveloppe qui répond."""
    vec = DummyVecEnv([lambda: Monitor(make())])
    vec.env_method("set_difficulty", 0.4, mixed_band=0.1)
    wrapper = vec.envs[0].env
    assert wrapper._difficulty == 0.4 and wrapper._mixed_band == 0.1
    assert wrapper.unwrapped._difficulty == 1.0  # l'environnement garde les départs du contrat


def test_handover_floor_is_configurable():
    env = JumpStart(RocketLandingEnv(EnvConfig(phase=3)), floor=10.0)
    env.set_difficulty(0.0)
    rng = np.random.default_rng(0)
    assert min(env.handover_altitude(0.0, rng) for _ in range(200)) >= 10.0


def test_jumpstart_transfer_suite():
    from rocket_mathis.experiments import runner

    cmd = runner.plan("phase3-jumpstart-transfert", None, 1.0)[0].command(8)
    assert "--jump-start" in cmd and "--init" in cmd
    assert cmd[cmd.index("--handover-floor") + 1] == "10"

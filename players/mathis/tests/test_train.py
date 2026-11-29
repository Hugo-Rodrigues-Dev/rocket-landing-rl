"""Les trois algorithmes se construisent et font quelques pas sur l'environnement."""

import pytest
from stable_baselines3.common.vec_env import DummyVecEnv

from rocket_mathis.env import RocketLandingEnv
from rocket_mathis.train import make_model


@pytest.mark.parametrize("algo", ["ppo", "sac", "td3"])
def test_algorithms_run(algo):
    env = DummyVecEnv([RocketLandingEnv])
    model = make_model(algo, env, gamma=0.995, seed=0, net=[16, 16], ent_coef=0.005, device="cpu")
    if algo != "ppo":
        model.learning_starts = 32
        model.batch_size = 16
    else:
        model.n_steps, model.batch_size = 64, 32
        model._setup_model()
    model.learn(total_timesteps=128)
    action, _ = model.predict(env.reset(), deterministic=True)
    assert action.shape == (1, 3)

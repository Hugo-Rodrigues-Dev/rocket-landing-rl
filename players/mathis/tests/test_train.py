"""Les trois algorithmes se construisent avec chaque réseau et font quelques pas."""

import pytest
import torch
from stable_baselines3.common.vec_env import DummyVecEnv

from rocket_mathis.env import OBS_LAYOUT, RocketLandingEnv
from rocket_mathis.networks import ARCHITECTURES, OBS_GROUPS, GroupedEncoder, group_indices, policy_kwargs
from rocket_mathis.train import make_model


@pytest.mark.parametrize("arch", list(ARCHITECTURES))
@pytest.mark.parametrize("algo", ["ppo", "sac", "td3"])
def test_algorithms_run(algo, arch):
    env = DummyVecEnv([RocketLandingEnv])
    model = make_model(algo, env, gamma=0.995, seed=0, arch=arch, ent_coef=0.005, device="cpu")
    if algo != "ppo":
        model.learning_starts = 32
        model.batch_size = 16
    else:
        model.n_steps, model.batch_size = 64, 32
        model._setup_model()
    model.learn(total_timesteps=128)
    action, _ = model.predict(env.reset(), deterministic=True)
    assert action.shape == (1, 3)


def test_groups_cover_the_observation_once():
    indices = sorted(i for group in OBS_GROUPS.values() for i in group_indices(group))
    assert indices == list(range(len(RocketLandingEnv().observation_space.low)))
    assert set().union(*OBS_GROUPS.values()) == set(OBS_LAYOUT)


def test_grouped_encoder_uses_each_group_separately():
    """Changer un seul groupe ne change que la sortie de son encodeur, avant la fusion."""
    encoder = GroupedEncoder(RocketLandingEnv().observation_space, group_dim=8, features_dim=16)
    obs = torch.zeros(2, 26)
    obs[1, group_indices(OBS_GROUPS["contexte"])] = 1.0
    parts = {name: encoder.encoders[name](obs[:, group_indices(f)]) for name, f in OBS_GROUPS.items()}
    assert torch.equal(parts["guidage"][0], parts["guidage"][1])
    assert not torch.equal(parts["contexte"][0], parts["contexte"][1])
    assert encoder(obs).shape == (2, 16)


def test_policy_kwargs_are_copies():
    kwargs = policy_kwargs("grouped")
    kwargs["net_arch"].append(1)
    assert ARCHITECTURES["grouped"]["net_arch"] == [256]

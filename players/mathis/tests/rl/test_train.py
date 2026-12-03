"""Les trois algorithmes se construisent avec chaque réseau et font quelques pas."""

from pathlib import Path

import numpy as np
import pytest
import torch
from stable_baselines3.common.vec_env import DummyVecEnv

from rocket_mathis.env import LAYOUTS, RocketLandingEnv
from rocket_mathis.env.config import EnvConfig
from rocket_mathis.rl.models import make_model
from rocket_mathis.rl.networks import ARCHITECTURES, GroupedEncoder, policy_kwargs

V2 = LAYOUTS["v2"]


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


@pytest.mark.parametrize("version", list(LAYOUTS))
@pytest.mark.parametrize("phase", [0, 2, 3])
def test_groups_cover_the_observation_once(version, phase):
    """Dans chaque version et chaque phase, chaque valeur de l'observation dans exactement un groupe."""
    layout = LAYOUTS[version]
    n_obs = RocketLandingEnv(EnvConfig(phase=phase, observation=version)).observation_space.shape[0]
    indices = sorted(i for group in layout.groups.values() for i in layout.indices(group, n_obs))
    assert indices == list(range(n_obs)) and n_obs in layout.sizes
    assert set().union(*layout.groups.values()) == set(layout.fields)


def test_grouped_encoder_uses_each_group_separately():
    """Changer un seul groupe ne change que la sortie de son encodeur, avant la fusion."""
    encoder = GroupedEncoder(RocketLandingEnv().observation_space, group_dim=8, features_dim=16)
    n = RocketLandingEnv().observation_space.shape[0]
    obs = torch.zeros(2, n)
    obs[1, V2.indices(V2.groups["contexte"], n)] = 1.0
    parts = {name: encoder.encoders[name](obs[:, V2.indices(f, n)]) for name, f in V2.groups.items()}
    assert torch.equal(parts["guidage"][0], parts["guidage"][1])
    assert not torch.equal(parts["contexte"][0], parts["contexte"][1])
    assert encoder(obs).shape == (2, 16)


def test_phase0_models_still_load():
    """Les modèles validés avec l'observation v1 (26 valeurs) se rechargent et jouent toujours."""
    from rocket_mathis.evaluation.policies import load_policy, policy_config

    for name in ("ppo-phase0.zip", "ppo-grouped-phase0.zip"):
        path = str(Path(__file__).parents[2] / "models" / name)
        config = policy_config(path, EnvConfig())
        assert config.observation == "v1"
        policy = load_policy(path, config)
        assert policy(RocketLandingEnv(config).reset(seed=0)[0]).shape == (3,)


def test_policy_kwargs_are_copies():
    kwargs = policy_kwargs("grouped")
    kwargs["net_arch"].append(1)
    assert ARCHITECTURES["grouped"]["net_arch"] == [256]


def test_contract_eval_logs_and_saves_the_best_model(tmp_path):
    """L'évaluation périodique, jouée en lot : journal comme l'EvalCallback de SB3, meilleur modèle."""
    from stable_baselines3.common.logger import KVWriter, Logger

    from rocket_mathis.rl.callbacks import ContractEvalCallback

    env = DummyVecEnv([RocketLandingEnv])
    model = make_model("ppo", env, gamma=0.995, seed=0, arch="mlp", ent_coef=0.005, device="cpu")
    model.n_steps, model.batch_size = 64, 32
    model._setup_model()

    class Memory(KVWriter):  # format de journal qui garde ce qu'on lui écrit
        def __init__(self):
            self.rows = []

        def write(self, values, key_excluded, step=0):
            self.rows.append(dict(values))

        def close(self):
            pass

    memory = Memory()
    model.set_logger(Logger(folder=None, output_formats=[memory]))
    envs = [RocketLandingEnv(EnvConfig()) for _ in range(2)]
    callback = ContractEvalCallback(envs, tmp_path, first_seed=1_000_000, episodes=3, eval_every=64)
    model.learn(total_timesteps=128, callback=callback)
    evals = [row for row in memory.rows if "eval/success_rate" in row]
    assert len(evals) == 2 and list(callback.seeds) == [1_000_000, 1_000_001, 1_000_002]  # mêmes vols
    assert all(row["eval/mean_ep_length"] >= 1 for row in evals)
    assert (tmp_path / "best_model.zip").exists()


@pytest.mark.parametrize("arch", list(ARCHITECTURES))
def test_transfer_from_phase2_acts_the_same(arch):
    """Modèle de phase 2 (28 entrées) → phase 3 (33) : mêmes actions, quelles que soient les
    observations du pont, tant que le nouveau modèle n'a rien appris."""
    from rocket_mathis.rl.networks import transfer_weights

    old = make_model(
        "ppo", DummyVecEnv([lambda: RocketLandingEnv(EnvConfig(phase=2))]), 0.998, 0, arch, 0.0, "cpu"
    )
    new = make_model(
        "ppo", DummyVecEnv([lambda: RocketLandingEnv(EnvConfig(phase=3))]), 0.998, 1, arch, 0.0, "cpu"
    )
    widened = transfer_weights(old.policy, new.policy)
    # seule la première couche qui lit les entrées s'élargit (politique et valeur pour mlp, l'encodeur
    # « contexte » pour grouped, partagé par la politique et la valeur)
    suffix = "net.0.weight" if arch == "mlp" else "encoders.contexte.0.weight"
    assert widened and all(name.endswith(suffix) for name in widened)
    obs = torch.randn(64, 33).numpy()
    np.testing.assert_allclose(
        new.predict(obs, deterministic=True)[0], old.predict(obs[:, :28], deterministic=True)[0], atol=1e-5
    )
    values_new = new.policy.predict_values(torch.as_tensor(obs))
    values_old = old.policy.predict_values(torch.as_tensor(obs[:, :28]))
    np.testing.assert_allclose(values_new.detach().numpy(), values_old.detach().numpy(), atol=1e-4)


@pytest.mark.parametrize("arch", list(ARCHITECTURES))
def test_critic_warmup_leaves_the_policy_untouched(arch):
    """Politique figée : après apprentissage, mêmes actions ; seul le critique a changé."""
    from rocket_mathis.rl.models import freeze_policy

    env = DummyVecEnv([lambda: RocketLandingEnv(EnvConfig(phase=3))])
    model = make_model("ppo", env, 0.998, 0, arch, 0.005, "cpu")
    model.n_steps, model.batch_size = 64, 32
    model._setup_model()
    obs = torch.randn(16, 33).numpy()
    actions = model.predict(obs, deterministic=True)[0]
    before = {k: v.clone() for k, v in model.policy.state_dict().items()}
    learning = freeze_policy(model, True)
    assert learning and all("value" in name or name.startswith("vf_") for name in learning)
    model.learn(total_timesteps=128)
    np.testing.assert_array_equal(model.predict(obs, deterministic=True)[0], actions)
    after = model.policy.state_dict()
    changed = {k for k in after if not torch.equal(after[k], before[k])}
    assert changed and all("value" in k or k.startswith("vf_") for k in changed)
    freeze_policy(model, False)
    assert all(p.requires_grad for p in model.policy.parameters())


def test_command_line_fills_the_train_config():
    from rocket_mathis.rl.train import TrainConfig, parse_args

    c = parse_args(
        ["--phase", "3", "--algo", "ppo", "--jump-start", "--handover-floor", "10", "--set", "w_touch=15"]
        + ["--init", "m.zip", "--critic-warmup", "100", "--no-curriculum", "--steps", "500"]
    )
    assert isinstance(c, TrainConfig)
    assert c.env.phase == 3 and c.env.reward.w_touch == 15 and c.overrides == ("w_touch=15",)
    assert c.jump_start and c.handover_floor == 10 and c.init == "m.zip" and c.critic_warmup == 100
    assert not c.curriculum and c.steps == 500 and c.envs == 8  # PPO : 8 environnements par défaut
    assert parse_args(["--algo", "sac"]).envs == 1


def test_versioned_models_load_with_their_algorithm_and_network():
    """load_model lit l'algorithme dans le fichier ; les modèles versionnés désignent le réseau par
    son chemin actuel (réenregistrés une fois après le découpage en sous-modules)."""
    import zipfile

    from rocket_mathis.rl.models import load_model
    from rocket_mathis.rl.networks import GroupedEncoder

    path = Path(__file__).parents[2] / "models" / "ppo-grouped-phase2.zip"
    with zipfile.ZipFile(path) as archive:
        assert b"rocket_mathis.rl.networks.GroupedEncoder" in archive.read("data")
    model = load_model(path)
    assert type(model).__name__ == "PPO" and model.observation_space.shape == (27,)
    assert isinstance(model.policy.features_extractor, GroupedEncoder)

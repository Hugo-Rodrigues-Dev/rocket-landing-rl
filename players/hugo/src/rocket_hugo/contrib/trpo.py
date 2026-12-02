"""Essais de TRPO et transfert des poids depuis un PPO."""

from stable_baselines3 import PPO


def make_direct_trpo(env, params, policy_kwargs):
    from sb3_contrib import TRPO

    policy_kwargs["log_std_init"] = -1.8
    return TRPO("MlpPolicy", env, n_steps=1024, policy_kwargs=policy_kwargs, **params)


# Compare les deux optimisations avec les poids initiaux du même pilote autonome.
def init_from_ppo(path, env, seed, learning_rate, gamma=None):
    from sb3_contrib import TRPO

    source = PPO.load(path, device="cpu")
    if source.observation_space != env.observation_space or source.action_space != env.action_space:
        raise ValueError("Le PPO source doit utiliser les mêmes observations et actions directes.")
    model = TRPO(
        source.policy_class,
        env,
        seed=seed,
        device="cpu",
        learning_rate=learning_rate,
        gamma=source.gamma if gamma is None else gamma,
        gae_lambda=source.gae_lambda,
        n_steps=source.n_steps,
        batch_size=source.batch_size,
        target_kl=0.001,
        policy_kwargs=source.policy_kwargs,
    )
    model.policy.load_state_dict(source.policy.state_dict())
    return model

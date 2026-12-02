"""Essais de TQC avec les mêmes réglages initiaux que SAC."""


def make_direct_tqc(env, params, policy_kwargs):
    from sb3_contrib import TQC

    return TQC(
        "MlpPolicy",
        env,
        learning_starts=512,
        train_freq=4,
        ent_coef=0.03,
        policy_kwargs=policy_kwargs,
        **params,
    )

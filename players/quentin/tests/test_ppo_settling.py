"""Contrôles de la reprise du PPO et des départs près du pont."""

import numpy as np
from stable_baselines3 import PPO

from rocket_mathis.rl.networks import GroupedEncoder
from rocket_quentin.ppo.settling_env import SettlingEnv
from rocket_quentin.ppo.settling_policy import SettlingEncoder, warm_start


def test_warm_start_keeps_the_first_three_actions_and_zeroes_rcs():
    original = SettlingEnv(3, context=False)
    extended = SettlingEnv(4)
    try:
        src = PPO(
            "MlpPolicy",
            original,
            n_steps=8,
            batch_size=8,
            device="cpu",
            policy_kwargs={
                "features_extractor_class": GroupedEncoder,
                "net_arch": [256],
            },
        )
        dst = PPO(
            "MlpPolicy",
            extended,
            n_steps=8,
            batch_size=8,
            device="cpu",
            policy_kwargs={
                "features_extractor_class": SettlingEncoder,
                "share_features_extractor": False,
                "net_arch": [256],
            },
        )
        warm_start(dst, src)
        obs, _ = extended.reset(seed=73)
        old_action, _ = src.predict(obs[:26], deterministic=True)
        new_action, _ = dst.predict(obs, deterministic=True)
        np.testing.assert_allclose(new_action[:3], old_action, rtol=0, atol=1e-7)
        np.testing.assert_array_equal(new_action[3:], np.zeros(3))
    finally:
        original.close()
        extended.close()


def test_approach_reset_recovers_the_real_state_and_remaining_time():
    source = SettlingEnv(4)
    try:
        source.reset(seed=83)
        obs, _, _, _, _ = source.step(np.zeros(6))
        state = source.capture_approach()
        target = SettlingEnv(4, starts=[state], approach_share=1.0)
        try:
            recovered, info = target.reset(seed=37)
            np.testing.assert_allclose(recovered, obs, rtol=0, atol=1e-6)
            np.testing.assert_allclose(target.data.qpos, source.data.qpos)
            assert info["fuel_remaining_kg"] == state.fuel
            assert target._decisions == state.decisions
        finally:
            target.close()
    finally:
        source.close()

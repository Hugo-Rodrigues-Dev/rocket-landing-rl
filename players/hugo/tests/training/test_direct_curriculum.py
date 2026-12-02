"""Vérifie le pilotage direct et l'indépendance des départs officiels."""

from pathlib import Path

import numpy as np
import pytest

from rocket_hugo.simulation.env import RocketLandingEnv
from rocket_hugo.simulation.phases import OFFICIAL_SEEDS
from rocket_hugo.training.direct_curriculum import (
    APPROACH_LEVELS,
    BRAKING_LEVELS,
    CONE_LEVELS,
    CURRICULUM_SEEDS,
    GIMBAL_FRACTION,
    HIGH_BRAKING_START,
    LEVELS,
    REFERENCE_GAMMA,
    REFERENCE_LEVELS,
    DirectCurriculum,
    approach_reward,
    attitude_cost,
    cone_potential,
    direct_observation,
    finish_cost,
    impact_cost,
    landing_potential,
    settle_cost,
    touchdown_cost,
)
from rocket_hugo.training.train_direct import (
    DirectSAC,
    DirectTD3,
    _init_trpo_from_ppo,
    _make_model,
    _publish_file,
    _restore_off_policy,
)


# À basse altitude et loin de l'axe, la même descente rapide devient moins favorable.
def test_cone_guidance_prefers_to_delay_descent_off_axis():
    observation = np.zeros(19)
    observation[0] = 0.2
    observation[2] = 0.05
    observation[11] = 1
    slow = cone_potential(observation)
    observation[5] = -0.2
    assert cone_potential(observation) < slow


# Le signal de fin de pose ne doit jamais changer la poussée après le premier contact.
def test_cone_guidance_keeps_policy_thrust_at_contact(monkeypatch):
    env = DirectCurriculum(len(CONE_LEVELS) - 1, phase=1, cone_guidance=True)
    env.reset(seed=7300)
    assert env.env.start_ranges == RocketLandingEnv.start_ranges
    actions = []

    def simulate(command):
        actions.append(command)
        return (
            env.raw,
            0,
            False,
            False,
            {"outcome": "flying", "is_success": False, "impact_vertical_m_s": -0.5, "time_s": 12},
        )

    monkeypatch.setattr(env.env, "step", simulate)
    _, engine_off_reward, *_ = env.step((-1.0, 0, 0))
    _, engine_on_reward, *_ = env.step((1.0, 0, 0))
    assert actions == [(-1.0, 0, 0), (1.0, 0, 0)]
    assert engine_off_reward > engine_on_reward
    env.close()


# La comparaison démarre avec les mêmes décisions et un compteur TRPO indépendant.
def test_trpo_initializes_from_the_same_direct_ppo_policy(tmp_path):
    pytest.importorskip("sb3_contrib")
    env = DirectCurriculum(7, phase=1)
    ppo = _make_model("ppo", env, seed=0)
    path = tmp_path / "ppo.zip"
    ppo.save(path)
    trpo = _init_trpo_from_ppo(path, env, seed=0, learning_rate=1e-5)
    obs, _ = env.reset(seed=7300)
    np.testing.assert_array_equal(
        ppo.predict(obs, deterministic=True)[0],
        trpo.predict(obs, deterministic=True)[0],
    )
    assert trpo.num_timesteps == 0


# Le signal d'impact cible le freinage près du pont et distingue les vitesses d'impact.
def test_impact_cost_targets_fast_descents_and_hard_landings():
    observation = np.zeros(19)
    observation[2] = 0.03
    observation[5] = -0.25
    info = {"outcome": "flying", "impact_vertical_m_s": None, "distance_to_center_m": 1.0}
    assert impact_cost(observation, info) > 0
    assert impact_cost(observation, {**info, "distance_to_center_m": 10.0}) == 0
    observation[5] = -0.05
    assert impact_cost(observation, info) == 0
    info["outcome"] = "hard_landing"
    slower = impact_cost(observation, {**info, "impact_vertical_m_s": -2.1})
    faster = impact_cost(observation, {**info, "impact_vertical_m_s": -5.0})
    assert faster > slower > 0
    assert (
        impact_cost(
            observation,
            {
                **info,
                "impact_vertical_m_s": -1.0,
                "hard_impact_vertical_m_s": -5.0,
            },
        )
        == faster
    )
    assert impact_cost(observation, {**info, "outcome": "landed", "impact_vertical_m_s": -1.0}) == 0


# Le coût cible le stationnaire bas près du pont et laisse une descente ordinaire intacte.
def test_touchdown_cost_only_penalizes_slow_descent_near_the_deck():
    obs = np.zeros(19)
    obs[2] = 0.03
    assert touchdown_cost(obs, 1.0) > touchdown_cost(obs, 10.0) > 0
    assert touchdown_cost(obs, 12.0) == 0
    obs[5] = -0.05
    assert touchdown_cost(obs, 1.0) == 0
    obs[2], obs[5] = 0.12, 0.0
    assert touchdown_cost(obs, 1.0) == 0


# La stabilisation valorise quatre pieds en appui et des vitesses relatives faibles.
def test_settle_cost_prefers_a_stable_rocket_on_the_deck():
    observation = np.zeros(19)
    observation[15:19] = 1
    assert settle_cost(observation) == 0
    observation[18] = 0
    missing_foot = settle_cost(observation)
    observation[3] = 0.1
    sliding = settle_cost(observation)
    observation[12] = 0.2
    assert settle_cost(observation) > sliding > missing_foot > 0


# Le réseau chargé fournit les actions de reprise avant toute mise à jour.
@pytest.mark.parametrize("algorithm", [DirectSAC, DirectTD3])
def test_off_policy_refills_replay_from_policy_before_training(monkeypatch, algorithm):
    model = algorithm(
        "MlpPolicy",
        DirectCurriculum(7),
        learning_starts=32,
        buffer_size=64,
        policy_kwargs={"net_arch": [8]},
        device="cpu",
        seed=1,
    )
    model.policy_warmup = True
    action = np.array([[0.75, -0.25, 0.5]], dtype=np.float32)
    monkeypatch.setattr(model, "predict", lambda obs, deterministic: (action, None))
    model.learn(total_timesteps=8)
    assert model._n_updates == 0
    assert model.replay_buffer.size() == 8
    np.testing.assert_array_equal(model.replay_buffer.actions[:8, 0], np.repeat(action, 8, axis=0))


# Une mise à jour applique deux taux distincts après le réglage partagé de SB3.
@pytest.mark.parametrize("algorithm", [DirectSAC, DirectTD3])
def test_off_policy_updates_keep_the_critic_rate_when_slowing_the_actor(algorithm):
    model = algorithm(
        "MlpPolicy",
        DirectCurriculum(7),
        learning_rate=3e-5,
        learning_starts=2,
        buffer_size=64,
        batch_size=4,
        policy_kwargs={"net_arch": [8]},
        device="cpu",
        seed=1,
    )
    model.actor_learning_rate = 1e-7
    model.learn(total_timesteps=8)
    assert model._n_updates > 0
    assert model.actor.optimizer.param_groups[0]["lr"] == 1e-7
    assert model.critic.optimizer.param_groups[0]["lr"] == 3e-5


# Un retour à la sauvegarde conserve l'horizon SAC et le décompte des décisions consommées.
def test_sac_recovery_retains_the_step_budget_and_replay_horizon(tmp_path):
    env = DirectCurriculum(7)
    model = DirectSAC("MlpPolicy", env, n_steps=8, buffer_size=32, device="cpu", seed=1)
    model.actor_learning_rate = 3e-7
    checkpoint = tmp_path / "best.zip"
    model.save(checkpoint)
    model.num_timesteps = 8192
    recovered = _restore_off_policy(model, env, checkpoint, seed=2)
    assert recovered.n_steps == 8
    assert recovered.replay_buffer.n_steps == 8
    assert recovered.actor_learning_rate == 3e-7
    assert recovered.num_timesteps == 8192
    assert recovered.learning_starts == 12288
    assert recovered.seed == 2


# Un refus de remplacer le fichier sous Windows ne doit pas bloquer le prochain bloc.
def test_checkpoint_can_be_published_if_replace_is_denied(tmp_path, monkeypatch):
    pending = tmp_path / "latest-in-progress.zip"
    target = tmp_path / "latest.zip"
    pending.write_bytes(b"new")
    target.write_bytes(b"old")

    def deny_replace(self, target):
        raise PermissionError

    monkeypatch.setattr(Path, "replace", deny_replace)
    _publish_file(pending, target)
    assert target.read_bytes() == pending.read_bytes() == b"new"


# Le coût de fin pénalise la remontée en vol et la poussée lorsque les pieds touchent déjà.
def test_finish_cost_targets_ascent_and_liftoff():
    observation, _ = RocketLandingEnv().reset(options={"start": "vertical"})
    descending = finish_cost(observation, 8, False, 0)
    observation[5] = 0.1
    assert finish_cost(observation, 8, False, 0) > descending
    assert finish_cost(observation, 24, False, 0) > finish_cost(observation, 8, False, 0)
    observation[15:19] = 1
    assert finish_cost(observation, 24, True, -1) < finish_cost(observation, 24, True, 0)


# Les départs hauts complètent l'entraînement sans changer les évaluations du palier.
def test_high_starts_mix_only_training_departures():
    training = DirectCurriculum(2, braking=True, mix_previous=True, high_starts=True)
    evaluation = DirectCurriculum(2, braking=True)
    observed = set()
    for seed in range(100):
        training.reset(seed=seed)
        evaluation.reset(seed=seed)
        observed.add(training.env.start_ranges)
        assert evaluation.env.start_ranges == BRAKING_LEVELS[2]
    assert observed == {BRAKING_LEVELS[1], BRAKING_LEVELS[2], HIGH_BRAKING_START}


# Le réseau de phase 0 voit les mêmes mesures au départ, puis suit le repère du pont mobile.
def test_direct_phase1_keeps_observation_shape_with_a_moving_barge():
    fixed = DirectCurriculum(7, braking=True)
    moving = DirectCurriculum(7, braking=True, phase=1)
    fixed_observation, _ = fixed.reset(seed=7300)
    moving_observation, _ = moving.reset(seed=7300)
    np.testing.assert_array_equal(fixed_observation, moving_observation)
    observation, _, _, _, info = moving.step((0, 0, 0))
    assert moving.observation_space.contains(observation)
    assert np.linalg.norm(info["barge_velocity_m_s"]) > 0


# À vitesse verticale égale, le recentrage doit rapporter plus qu'une dérive vers l'extérieur.
def test_approach_reward_favors_centering():
    observation, _ = RocketLandingEnv().reset(options={"start": "vertical"})
    observation[0] = 0.04
    observation[5] = -9 / 20
    towards = observation.copy()
    towards[0], towards[3] = 0.039, -1.8 / 20
    away = observation.copy()
    away[0], away[3] = 0.041, 1.8 / 20
    assert approach_reward(observation, towards) > approach_reward(observation, away)


# Une légère inclinaison coûte peu. Basculer fort ou tourner vite coûte davantage.
def test_attitude_cost_penalizes_tilt_and_rotation():
    env = RocketLandingEnv()
    observation, _ = env.reset(options={"start": "vertical"})
    upright = attitude_cost(observation)
    observation[11] = np.cos(np.deg2rad(10.0))
    slight_tilt = attitude_cost(observation)
    observation[11] = np.cos(np.deg2rad(45.0))
    assert upright < slight_tilt < attitude_cost(observation)
    observation[11] = 1
    observation[12] = 0.25
    assert attitude_cost(observation) > slight_tilt


# Le dernier palier reproduit exactement la physique et le départ du contrat.
def test_final_level_preserves_contract_start():
    reference = RocketLandingEnv()
    env = DirectCurriculum(len(LEVELS) - 1)
    expected, _ = reference.reset(seed=CURRICULUM_SEEDS.start)
    observation, _ = env.reset(seed=CURRICULUM_SEEDS.start)
    np.testing.assert_array_equal(env.raw, expected)
    np.testing.assert_array_equal(observation, direct_observation(expected))
    assert env.observation_space.contains(observation)
    approach_env = DirectCurriculum(len(APPROACH_LEVELS) - 1, approach=True)
    approach_env.reset(seed=CURRICULUM_SEEDS.start)
    np.testing.assert_array_equal(approach_env.raw, expected)
    braking_env = DirectCurriculum(len(BRAKING_LEVELS) - 1, braking=True)
    braking_env.reset(seed=CURRICULUM_SEEDS.start)
    np.testing.assert_array_equal(braking_env.raw, expected)
    reference_env = DirectCurriculum(len(REFERENCE_LEVELS) - 1, reference=True)
    reference_env.reset(seed=CURRICULUM_SEEDS.start)
    np.testing.assert_array_equal(reference_env.raw, expected)
    assert set(CURRICULUM_SEEDS).isdisjoint(OFFICIAL_SEEDS)


# La fusée répond à la commande du réseau, avec seulement un facteur constant sur la tuyère.
def test_three_direct_actions_reach_mujoco():
    reference = RocketLandingEnv()
    env = DirectCurriculum(len(LEVELS) - 1)
    reference.reset(seed=CURRICULUM_SEEDS.start)
    env.reset(seed=CURRICULUM_SEEDS.start)
    thrust, x, y = 0.25, -0.5, 0.75
    expected, _, expected_end, expected_limit, expected_info = reference.step(
        (thrust, x * GIMBAL_FRACTION, y * GIMBAL_FRACTION)
    )
    actual, _, ended, limited, info = env.step((thrust, x, y))
    np.testing.assert_array_equal(actual, direct_observation(expected))
    peak = info.pop("peak_tilt_deg")
    assert peak >= reference._tilt_deg() - 1e-3
    assert (ended, limited, info) == (expected_end, expected_limit, expected_info)


# Le guidage mesure le progrès entre deux états. Une sortie de zone garde un coût terminal.
def test_reference_reward_keeps_potential_at_end():
    env = DirectCurriculum(0, reference=True)
    env.reset(seed=CURRICULUM_SEEDS.start, options={"start": "vertical"})
    while True:
        previous = landing_potential(env.raw)
        _, reward, terminated, truncated, info = env.step((-1, 0, 0))
        if terminated or truncated:
            break
    assert info["outcome"] == "hard_landing"
    expected = REFERENCE_GAMMA * landing_potential(env.raw) - previous - 0.1 - 100
    np.testing.assert_allclose(reward, expected)

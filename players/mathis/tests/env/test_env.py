"""Vérifications de l'environnement Gymnasium : API, départ, fins d'épisode, barge mobile."""

import warnings

import gymnasium as gym
import mujoco
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import rocket_mathis  # noqa: F401  (enregistre l'environnement)
from rocket_mathis.env import RocketLandingEnv, decode
from rocket_mathis.env.config import EnvConfig
from rocket_mathis.env.observation import encode
from rocket_mathis.env.observation.v1 import LOG_ALTITUDE_SCALE
from rocket_mathis.sim.scene import BASE_DEPTH, DECK_TOP_Z

OFF = np.array([-1.0, 0.0, 0.0])  # moteur éteint
HOVER = np.array([0.0, 0.0, 0.0])  # T_MAX / 2 = poids : vol stationnaire


@pytest.fixture
def env():
    e = RocketLandingEnv()
    yield e
    e.close()


def place(env, base_height, vz=0.0, x=0.0):
    """Fusée droite, immobile, bas des pieds à base_height au-dessus du pont."""
    env.reset(seed=0)
    qpos = env.init_qpos.copy()
    qpos[:3] = [x, 0.0, DECK_TOP_Z + base_height + BASE_DEPTH]
    qpos[3:7] = [1, 0, 0, 0]
    qvel = np.zeros(env.model.nv)
    qvel[2] = vz
    env.set_state(qpos, qvel)
    mujoco.mj_forward(env.model, env.data)


def run(env, action, max_steps=1000):
    for _ in range(max_steps):
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            return obs, terminated, truncated, info
    raise AssertionError("l'épisode ne s'est pas terminé")


def test_gymnasium_api():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # Box(-inf, inf) volontaire
        check_env(gym.make("rocket_mathis/RocketLanding-v0").unwrapped, skip_render_check=True)


def test_same_seed_same_episode(env):
    rng = np.random.default_rng(0)
    actions = rng.uniform(-1, 1, size=(40, 3))
    trajectories = []
    for _ in range(2):
        obs, _ = env.reset(seed=123)
        trajectories.append([obs] + [env.step(a)[0] for a in actions])
    np.testing.assert_array_equal(np.array(trajectories[0]), np.array(trajectories[1]))


def test_reset_follows_contract(env):
    c = EnvConfig()
    for seed in range(200):
        obs, _ = env.reset(seed=seed)
        o = decode(obs)
        pos, vel = o["position"], o["velocity"]
        tilt = np.degrees(np.arccos(o["z_axis"][2]))
        assert c.start.altitude[0] <= pos[2] <= c.start.altitude[1] + 1e-3
        assert np.linalg.norm(pos[:2]) <= c.start.offset_radius + 1e-3
        assert c.start.vertical_speed[0] - 0.5 <= vel[2] <= c.start.vertical_speed[1] + 0.5  # + rotation
        assert tilt <= c.start.max_tilt_deg + 1e-3
        assert not env.measure().feet.any()
        assert o["time_left"][0] == 1.0


def test_resting_on_deck_is_landed(env):
    place(env, base_height=0.02)
    obs, terminated, _, info = run(env, OFF)
    assert terminated and info["outcome"] == "landed" and info["is_success"]
    o = decode(obs)
    assert env.measure().feet.all()
    assert np.linalg.norm(o["position"]) < 0.1


def test_fast_touchdown_is_hard_landing(env):
    place(env, base_height=0.5, vz=-4.0)
    _, terminated, _, info = run(env, OFF)
    assert terminated and info["outcome"] == "hard_landing"
    assert info["impact_speed"] < -2.0


def test_free_fall_from_start_fails(env):
    env.reset(seed=1)
    _, terminated, _, info = run(env, OFF)
    assert terminated and info["outcome"] in {"crash", "hard_landing", "water"}  # chute libre : jamais posée


def test_missing_the_deck_is_water(env):
    place(env, base_height=3.0, x=20.0)
    _, terminated, _, info = run(env, OFF)
    assert terminated and info["outcome"] == "water"


def test_hovering_until_timeout_is_a_failure(env):
    """Le temps limite fait partie de la tâche : échec, et l'agent voit le temps restant."""
    place(env, base_height=50.0)
    obs, terminated, truncated, info = run(env, HOVER)
    assert terminated and not truncated and info["outcome"] == "timeout"
    assert info["reward_terms"]["final"] == env.config.reward.failure_reward
    assert env.data.time == pytest.approx(30.0, abs=env.config.control_dt)
    assert decode(obs)["time_left"][0] == pytest.approx(0.0, abs=1e-6)


def test_observation_features_v1():
    """Observation v1 (rejouer les anciens modèles) : écart à v_ref et altitude log."""
    env = RocketLandingEnv(EnvConfig(observation="v1"))
    place(env, base_height=50.0, vz=-12.5)  # v_ref à 50 m : −12,5 m/s, l'écart est nul
    o = decode(encode(env.config, env.measure()))
    np.testing.assert_allclose(o["velocity_error"], 0.0, atol=1e-5)
    assert o["log_altitude"][0] == pytest.approx(np.log1p(50) / LOG_ALTITUDE_SCALE, rel=1e-5)


def barge_position(env):
    return env.data.xpos[env.barge.body].copy()


def test_barge_moves_in_phase_1():
    env = RocketLandingEnv(EnvConfig(phase=1))
    env.reset(seed=3)
    start = barge_position(env)
    velocities = []
    for _ in range(100):
        obs, *_ = env.step(HOVER)
        velocities.append(env.barge.velocity.copy())  # repère du monde : l'observation tourne avec la fusée
    velocities = np.array(velocities)
    accelerations = np.linalg.norm(np.diff(velocities, axis=0), axis=1) / env.config.control_dt
    assert np.linalg.norm(barge_position(env) - start) > 0.5
    assert np.linalg.norm(velocities, axis=1).max() <= 3.0 + 1e-6
    assert accelerations.max() <= env.config.barge.max_accel + 1e-3  # pas d'à-coups
    assert barge_position(env)[2] == pytest.approx(0.0, abs=1e-3)  # pas de vagues avant la phase 3


def test_barge_still_in_phase_0(env):
    env.reset(seed=3)
    for _ in range(20):
        obs, *_ = env.step(HOVER)
    assert not barge_position(env).any()
    assert not decode(obs)["barge_velocity"].any()


def test_landed_rocket_rides_the_moving_barge():
    """La barge a une vraie vitesse : le frottement entraîne la fusée posée, qui reste « posée »."""
    env = RocketLandingEnv(EnvConfig(phase=1))
    env.reset(seed=0)
    env.barge.velocity = np.array([2.0, -1.0])
    qpos = env.data.qpos.copy()
    qpos[:3] = [0.0, 0.0, DECK_TOP_Z + 0.02 + BASE_DEPTH]
    qpos[3:7] = [1, 0, 0, 0]
    qvel = np.zeros(env.model.nv)
    qvel[:2] = env.barge.velocity  # déjà à la vitesse de la barge, comme après l'approche
    qvel[env.barge.drift_dofs] = env.barge.velocity
    env.set_state(qpos, qvel)
    mujoco.mj_forward(env.model, env.data)
    _, terminated, _, info = run(env, OFF)
    assert terminated and info["outcome"] == "landed"


def test_engine_cuts_off_at_touchdown(env):
    """Même à pleine poussée commandée, le moteur reste éteint après le premier contact."""
    place(env, base_height=0.05, vz=-0.5)
    full = np.array([1.0, 0.0, 0.0])
    for _ in range(20):
        _, _, terminated, _, info = env.step(full if env.touched else OFF)
        if terminated:
            break
    assert info["outcome"] == "landed"
    assert not env.data.ctrl[env.engine.actuators].any()


def test_touchdown_at_the_time_limit_can_still_land(env):
    """Posée juste avant 30 s : la fusée a le temps de se stabiliser, ce n'est pas un échec."""
    place(env, base_height=0.05, vz=-0.5)
    env.steps = env.max_steps - 1
    _, terminated, _, info = run(env, OFF)
    assert terminated and info["outcome"] == "landed"


def test_observation_is_invariant_to_heading(env):
    """Même situation tournée autour de l'axe du pont : l'observation de cap est identique."""
    observations = []
    for yaw in (0.0, 2.0):
        place(env, base_height=30.0, vz=-5.0)
        qpos, qvel = env.data.qpos.copy(), env.data.qvel.copy()
        qpos[:2] = 12.0 * np.cos(yaw), 12.0 * np.sin(yaw)  # décalage de 12 m, tourné de yaw
        qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]  # fusée tournée de yaw
        qvel[:2] = 2.0 * np.cos(yaw), 2.0 * np.sin(yaw)
        env.set_state(qpos, qvel)
        mujoco.mj_forward(env.model, env.data)
        observations.append(encode(env.config, env.measure()))
    np.testing.assert_allclose(observations[0], observations[1], atol=1e-5)


# ---------------------------------------------------------------------------- phase 2


def test_phase2_thrust_has_a_floor_and_burns_fuel():
    """Phase 2 : action < 0 = moteur éteint, 0 = 60 %, 1 = 100 % ; le carburant et la masse baissent."""
    env = RocketLandingEnv(EnvConfig(phase=2))
    obs, _ = env.reset(seed=0)
    assert obs.shape == (28,) and decode(obs)["fuel"][0] == 1.0
    assert env.thrust(-0.1) == 0.0
    assert env.thrust(0.0) == pytest.approx(0.6 * 19_620)
    assert env.thrust(1.0) == pytest.approx(19_620)
    mass0 = env.model.body_mass[env.rocket.body]
    obs, *_, info = env.step(np.array([1.0, 0, 0, 0, 0, 0]))  # 0,1 s à pleine poussée
    burned = 19_620 * 0.1 / (300 * 9.81)  # ṁ = T / (Isp · g)
    assert info["fuel_remaining"] == pytest.approx(50.0 - burned, rel=1e-6)
    assert info["reward_terms"]["fuel"] == pytest.approx(-burned, rel=1e-6)  # w_fuel = 1 par kg
    assert env.model.body_mass[env.rocket.body] == pytest.approx(mass0 - burned, rel=1e-6)
    _, *_, info = env.step(np.array([-1.0, 0, 0, 0, 0, 0]))  # éteint : rien ne brûle
    assert info["fuel_remaining"] == pytest.approx(50.0 - burned, rel=1e-6)


def test_phase2_empty_tank_stops_the_engine():
    env = RocketLandingEnv(EnvConfig(phase=2))
    env.reset(seed=0)
    env.fuel = 0.05  # moins qu'une décision à pleine poussée
    env.step(np.array([1.0, 0, 0, 0, 0, 0]))
    assert env.fuel == 0.0 and not env.data.ctrl[env.engine.actuators].any()
    assert env.thrust(1.0) == 0.0


def test_rcs_from_phase_2_turn_the_rocket_without_fuel():
    """RCS (proposition de contrat v2) : 3 actions de plus dès la phase 2, un couple pur sans carburant."""
    assert RocketLandingEnv(EnvConfig(phase=1)).action_space.shape == (3,)
    assert RocketLandingEnv(EnvConfig(phase=2, rcs_phase=4)).action_space.shape == (3,)
    env = RocketLandingEnv(EnvConfig(phase=2))
    assert env.action_space.shape == (6,)
    obs, _ = env.reset(seed=0)
    omega0 = decode(obs)["angular_velocity"]
    obs, *_, info = env.step(np.array([-1.0, 0, 0, 1.0, 0, 0]))  # moteur éteint, RCS en tangage
    assert info["fuel_remaining"] == 50.0 and info["ignitions"] == 0
    assert decode(obs)["angular_velocity"][0] - omega0[0] > 0.005  # 1 000 N·m pendant 0,1 s


def test_fast_path_gives_the_same_flight(monkeypatch):
    """La boucle d'un bloc en C (loin du pont) donne le même vol que les sous-pas un par un."""
    from rocket_mathis.control import SingleBurnController

    def fly(force_slow: bool):
        env = RocketLandingEnv(EnvConfig(phase=2))
        if force_slow:
            monkeypatch.setattr(env.sensors, "far_from_deck", lambda data, dt: False)
        policy = SingleBurnController(env.config)
        obs, _ = env.reset(seed=10_001)
        states, done = [], False
        while not done:
            obs, reward, terminated, truncated, info = env.step(policy(obs))
            states.append(np.concatenate([env.data.qpos, env.data.qvel, [reward, env.fuel]]))
            done = terminated or truncated
        return np.array(states), info["outcome"]

    fast, outcome = fly(False)
    slow, slow_outcome = fly(True)
    assert outcome == slow_outcome
    # carburant décompté d'un bloc plutôt que sous-pas par sous-pas : écarts d'arrondi seulement
    np.testing.assert_allclose(fast, slow, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("phase", [0, 2, 3])
def test_braking_observations_v1(phase):
    """Observation v1-freinage : 35 valeurs dans toutes les phases (absentes à 0), freinage en [32:35]."""
    config = EnvConfig(phase=phase, observation="v1-freinage")
    env = RocketLandingEnv(config)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (35,) == env.observation_space.shape
    plain = RocketLandingEnv(EnvConfig(phase=phase, observation="v1")).reset(seed=0)[0]
    np.testing.assert_array_equal(obs[: len(plain)], plain)  # même début que sans l'option
    assert not obs[len(plain) : 32].any()
    decel, throttle, _ = decode(obs)["braking"]
    assert decel > 0 and throttle > 0  # la fusée tombe : il faudra freiner


def test_engine_hysteresis():
    """Seuil de ±0,2 : allumé au-dessus de +0,2, éteint seulement sous −0,2, poussée minimale entre."""
    env = RocketLandingEnv(EnvConfig(phase=2).with_overrides(["engine_hysteresis=0.2"]))
    env.reset(seed=0)
    assert env.thrust(0.1) == 0.0  # éteint : 0,1 ne suffit pas à allumer
    env.step(np.array([0.5, 0, 0, 0, 0, 0]))  # allumé
    minimum = env.config.fuel.min_throttle * 19_620
    assert env.thrust(-0.1) == pytest.approx(minimum)  # reste allumé, à la poussée minimale
    assert env.thrust(-0.3) == 0.0


def test_single_burn_engine_never_cuts():
    """single_burn : sous 0, éteint avant l'allumage, poussée minimale après (jusqu'au contact)."""
    env = RocketLandingEnv(EnvConfig(phase=2).with_overrides(["single_burn=true"]))
    env.reset(seed=0)
    assert env.thrust(-1.0) == 0.0  # pas encore allumé
    env.step(np.array([0.5, 0, 0, 0, 0, 0]))
    minimum = env.config.fuel.min_throttle * 19_620
    assert env.thrust(-1.0) == pytest.approx(minimum)  # ne coupe plus
    assert env.thrust(1.0) == pytest.approx(19_620)
    for _ in range(5):
        _, _, _, _, info = env.step(np.array([-1.0, 0, 0, 0, 0, 0]))
    assert info["ignitions"] == 1
    env.fuel = 0.0
    assert env.thrust(1.0) == 0.0  # réservoir vide


def test_landing_times_are_measured():
    """Durée du vol jusqu'au premier contact, puis du contact à la fusée immobile."""
    env = RocketLandingEnv()
    place(env, base_height=0.1)
    _, _, _, info = run(env, OFF)
    assert info["outcome"] == "landed"
    assert 0.0 < info["touchdown_time"] < 1.0
    assert 0.0 <= info["settle_time"] < 3.0

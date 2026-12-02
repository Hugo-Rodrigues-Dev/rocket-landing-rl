"""Vérifie la coupure effective et le rejeu des instantanés avant le contact."""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from rocket_quentin.ppo.actuator_env import ActuatorTerminalEnv
from rocket_quentin.ppo.terminal_env import TerminalEnv
from rocket_quentin.ppo.terminal_experiment import action_for, flights, load_bank, save_bank


@pytest.mark.parametrize("auto_cut", [True, False])
def test_cutoff_changes_actual_thrust_after_first_contact(auto_cut):
    env = TerminalEnv(3, auto_cut=auto_cut)
    try:
        env.reset(seed=42)
        env._impact_speed = 0.5
        env.contact_time = float(env.data.time)
        _, _, _, _, info = env.step(np.array([0.8, 0, 0]))
        assert env.engine_metrics()["engine_on_at_end"] is (not auto_cut)
        assert bool(info["fuel_remaining_kg"] < 80) is (not auto_cut)
        assert env.powered_after_contact == pytest.approx(0.0 if auto_cut else 0.1)
    finally:
        env.close()


def test_bank_keeps_fuel_and_running_engine_and_rejects_contract_seeds(tmp_path):
    env = TerminalEnv(3)
    try:
        env.reset(seed=6000)
        obs, _, _, _, info = env.step(np.array([0.8, 0, 0]))
        state = env.capture_approach()
        bank = tmp_path / "bank.npz"
        for seed in (10000, 6000):
            save_bank(bank, [(seed, 4.0, state)], [{"seed": seed, "outcome": "landed"}])
            if seed == 10000:
                with pytest.raises(ValueError, match="graines du contrat"):
                    load_bank(bank, 3)
        replay = TerminalEnv(3, starts=load_bank(bank, 3), approach_share=1)
        try:
            replay_obs, replay_info = replay.reset(seed=20)
            np.testing.assert_allclose(obs, replay_obs, atol=1e-6)
            assert replay_info["fuel_remaining_kg"] == info["fuel_remaining_kg"]
            assert replay.engine_on
        finally:
            replay.close()
    finally:
        env.close()


@pytest.mark.parametrize(("requested", "expected"), [(-0.1, 0.0), (0.0, 0.6), (1.0, 1.0)])
def test_centered_throttle_preserves_motor_minimum(requested, expected):
    env = TerminalEnv(3, centered_throttle=True)
    try:
        env.reset(seed=42)
        env.step(np.array([requested, 0, 0]))
        assert env.geometry()["thrust_fraction"] == pytest.approx(expected)
    finally:
        env.close()


def test_20_hz_keeps_30_seconds_and_rejects_a_10_hz_bank(tmp_path):
    env = TerminalEnv(3, control_hz=20)
    try:
        env.reset(seed=42)
        _, _, _, _, _ = env.step(np.zeros(3))
        assert env.data.time == pytest.approx(0.05)
        assert env._max_decisions * env.decision_interval == 30
        bank = tmp_path / "bank.npz"
        save_bank(bank, [(6000, 4.0, env.capture_approach())], [{"seed": 6000, "outcome": "landed"}])
        with pytest.raises(ValueError, match="autre fréquence"):
            load_bank(bank, 3, control_hz=20)
    finally:
        env.close()


def test_mathis_rules_accept_stable_feet_five_millimetres_above_deck():
    env = TerminalEnv(3, wave_scale=0)
    try:
        env.reset(seed=42)
        env._joint.qpos[:2] = env._deck_position[:2]
        env._joint.qpos[3:] = [1, 0, 0, 0]
        env._joint.qvel[:] = 0
        mujoco.mj_forward(env.model, env.data)
        env._joint.qpos[2] += 0.005 - env.clearance()
        mujoco.mj_forward(env.model, env.data)
        contacts, outcome = env._check_outcome()
        assert not contacts.any() and outcome is None
        env.mathis_landing = True
        assert env._check_outcome()[1] == "landed"
        env._joint.qpos[2] += 0.01
        mujoco.mj_forward(env.model, env.data)
        assert env._check_outcome()[1] is None
    finally:
        env.close()


@pytest.mark.parametrize("touched", [True, False])
def test_mathis_grace_period_requires_contact_and_resets_per_episode(touched):
    env = TerminalEnv(3, mathis_landing=True)
    try:
        env.reset(seed=42)
        env._decisions = 299
        if touched:
            env.contact_time = 29.0
        _, _, _, truncated, _ = env.step(np.zeros(3))
        assert truncated is not touched
        assert env._max_decisions == (320 if touched else 300)
        if touched:
            env._decisions = 319
            assert env.step(np.zeros(3))[3]
        env.reset(seed=43)
        assert env._max_decisions == 300
    finally:
        env.close()


def test_batched_flights_keep_seed_order_and_switch_pilots(monkeypatch):
    class Pilot:
        def __init__(self, action, hz, observation_space):
            self.action = action
            self.terminal_hz = hz
            self.observation_space = observation_space
            self.batch_sizes = []

        def predict(self, obs, deterministic):
            assert deterministic
            self.batch_sizes.append(len(obs))
            return np.repeat([self.action], len(obs), axis=0), None

    original_reset = TerminalEnv.reset

    def vertical_reset(self, *, seed):
        return original_reset(self, seed=seed, options={"vertical_demo": True})

    monkeypatch.setattr(TerminalEnv, "reset", vertical_reset)
    env = TerminalEnv(4)
    approach = Pilot([-1, 0, 0], 10, env.observation_space)
    specialist = Pilot([-1, 0, 0, 0.1, 0.1, 0.1], 20, env.observation_space)
    env.close()
    options = dict(approach=approach, handover=8, use_rcs=False, collect=True, heights=(30,))
    seeds = [42, 9, 42]
    singles, single_snapshots = flights(specialist, seeds, 4, False, batch_size=1, **options)
    batch, batch_snapshots = flights(specialist, seeds, 4, False, batch_size=2, **options)
    assert singles == batch
    assert [row["seed"] for row in batch] == seeds
    assert all(row["handover_time_s"] is not None for row in batch)
    assert [seed for seed, _, _ in single_snapshots] == [seed for seed, _, _ in batch_snapshots] == seeds
    assert 2 in approach.batch_sizes and 2 in specialist.batch_sizes


def test_native_actuators_match_the_world_wrench_for_thrust_and_rcs():
    reference = TerminalEnv(4, auto_cut=False)
    native = ActuatorTerminalEnv(4, auto_cut=False)
    try:
        for env in (reference, native):
            env.reset(seed=5200)
            env.step([0.8, 0.4, -0.7, 0.3, -0.25, 0.12])
        np.testing.assert_allclose(native.data.qpos, reference.data.qpos, rtol=0, atol=1e-12)
        np.testing.assert_allclose(native.data.qvel, reference.data.qvel, rtol=0, atol=1e-12)
        assert native._fuel.remaining_kg == reference._fuel.remaining_kg
    finally:
        reference.close()
        native.close()


def test_native_actuators_stop_thrust_when_the_tank_runs_out():
    env = ActuatorTerminalEnv(4, auto_cut=False)
    try:
        env.reset(seed=5200)
        action = [1, 0, 0, 0, 0, 0]
        env._fuel._set_remaining(0.001)
        info = env.step(action)[-1]
        assert info["fuel_remaining_kg"] == 0
        assert not env.engine_on
        assert not env.data.ctrl[:3].any()
    finally:
        env.close()


@pytest.mark.parametrize("phase", range(4))
def test_phase_four_policy_uses_no_wind_input_or_rcs_command_on_earlier_phases(phase):
    with TerminalEnv(4) as phase_four, TerminalEnv(phase) as env:
        size = phase_four.observation_space.shape[0]

        def predict(obs, deterministic):
            assert deterministic
            assert obs.shape == (1, size)
            np.testing.assert_array_equal(obs[0, -2:], 0)
            return np.array([[-1, 0, 0, 1, 1, 1]]), None

        model = SimpleNamespace(observation_space=phase_four.observation_space, predict=predict)
        obs, _ = env.reset(seed=5200)
        actions = action_for(model, obs[None, :], phase)
        np.testing.assert_array_equal(actions, [[-1, 0, 0]])
        _, _, _, _, info = env.step(actions[0])
        assert ("fuel_remaining_kg" in info) == (phase >= 2)

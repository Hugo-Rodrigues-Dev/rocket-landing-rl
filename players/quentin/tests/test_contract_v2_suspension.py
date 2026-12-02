import mujoco
import numpy as np
import pytest

from rocket_quentin.common.env import LEG_NAMES
from rocket_quentin.ppo.contract_v2_env import ContractV2TerminalEnv


@pytest.mark.parametrize("phase", range(5))
def test_contract_v2_initial_state_and_controls(phase):
    rigid = ContractV2TerminalEnv(phase)
    suspended = ContractV2TerminalEnv(phase, suspension=True)
    _, info = suspended.reset(seed=10_000)
    rigid.reset(seed=10_000)

    np.testing.assert_allclose(suspended._joint.qpos, rigid._joint.qpos)
    np.testing.assert_allclose(suspended._joint.qvel, rigid._joint.qvel)
    assert suspended.base_depth == pytest.approx(rigid.base_depth)
    assert suspended.action_space.shape == ((6,) if phase >= 2 else (3,))
    assert suspended.model.body_subtreemass[suspended._rocket.id] == pytest.approx(
        1050 if phase >= 2 else 1000
    )
    if phase >= 2:
        assert info["fuel_remaining_kg"] == 50
    if phase >= 3:
        np.testing.assert_allclose(suspended._waves.amplitude, [0.5, *np.radians([2.1, 2.1])])


def test_suspension_applies_damping_when_the_feet_touch():
    def drop(suspended):
        env = ContractV2TerminalEnv(0, suspension=suspended)
        env.reset(seed=10_000)
        env._joint.qpos[:] = [0, 0, 1 + env.base_depth + 0.006, 1, 0, 0, 0]
        env._joint.qvel[:] = [0, 0, -2, 0, 0, 0]
        model, data = env.model, env.data
        mujoco.mj_forward(model, data)
        feet = [data.joint(f"{name}_suspension") for name in LEG_NAMES] if suspended else []
        max_acceleration, compression = 0.0, 0.0
        for _ in range(round(1 / model.opt.timestep)):
            previous = env._joint.qvel[2]
            mujoco.mj_step(model, data)
            max_acceleration = max(max_acceleration, (env._joint.qvel[2] - previous) / model.opt.timestep)
            compression = max(compression, *[-foot.qpos[0] for foot in feet]) if feet else 0
        return max_acceleration, compression

    rigid_peak, _ = drop(False)
    suspension_peak, compression = drop(True)
    assert 0.02 < compression < 0.30
    assert suspension_peak < rigid_peak


def test_contract_v2_grants_two_seconds_only_after_contact():
    env = ContractV2TerminalEnv(0, suspension=True, control_hz=10)
    idle = [-1, 0, 0]
    for touched in (False, True):
        env.reset(seed=10_000)
        env._decisions = env._flight_decisions - 1
        if touched:
            env._impact_speed = 1.0
            env._impact_tilt = 0.0
        _, _, _, truncated, info = env.step(idle)
        assert truncated == (not touched)
        assert info["outcome"] == (None if touched else "timeout")
        assert env._max_decisions == env._flight_decisions + (20 if touched else 0)

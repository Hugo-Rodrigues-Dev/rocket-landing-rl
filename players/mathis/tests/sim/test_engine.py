"""Vérifications du moteur : vol stationnaire, accélération, sens et intensité du couple."""

import mujoco
import numpy as np
import pytest

from rocket_mathis.sim.engine import GIMBAL_MAX, T_MAX, Engine, thrust_direction
from rocket_mathis.sim.scene import load_model

G = 9.81


@pytest.fixture
def sim():
    model = load_model()
    data = mujoco.MjData(model)
    data.qpos[2] = 50.0  # en l'air, loin de tout contact
    mujoco.mj_forward(model, data)
    return model, data, Engine(model)


def fly(model, data, engine, seconds, thrust, gimbal):
    engine.apply(data, thrust, gimbal)  # une commande suffit : les actionneurs tournent avec la fusée
    while data.time < seconds:
        mujoco.mj_step(model, data)


def rotational_inertia(model, data):
    """Inertie de la fusée entière (jambes comprises) autour de ses axes passant par son centre de
    masse. L'articulation libre tourne autour de l'origine du corps : on retire le terme de
    transport M·d² (fusée droite, centre de masse sur l'axe, sous l'origine)."""
    full = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, data, full)
    body = model.body("fusee").id
    d = data.subtree_com[body] - data.xpos[body]
    total = model.body_subtreemass[body]
    return np.diag(full)[3:6] - total * np.array(
        [d[1] ** 2 + d[2] ** 2, d[0] ** 2 + d[2] ** 2, d[0] ** 2 + d[1] ** 2]
    )


def mass(model):
    return model.body_subtreemass[model.body("fusee").id]


def test_thrust_direction_is_along_axis_at_zero_gimbal():
    assert thrust_direction(np.zeros(2)) == pytest.approx([0, 0, 1])
    assert np.linalg.norm(thrust_direction(np.array([0.1, -0.15]))) == pytest.approx(1)


def test_hover_when_thrust_equals_weight(sim):
    model, data, engine = sim
    fly(model, data, engine, 2.0, mass(model) * G, [0, 0])
    assert data.qpos[2] == pytest.approx(50.0, abs=1e-3)
    assert np.abs(data.qvel).max() < 1e-6


def test_full_thrust_accelerates_at_one_g(sim):
    model, data, engine = sim
    fly(model, data, engine, 1.0, T_MAX, [0, 0])
    assert data.qvel[2] == pytest.approx(G * data.time, rel=1e-3)


@pytest.mark.parametrize("axis", [0, 1])
def test_gimbal_torque_sign_and_magnitude(sim, axis):
    model, data, engine = sim
    gimbal = np.zeros(2)
    gimbal[axis] = GIMBAL_MAX
    thrust = mass(model) * G
    fly(model, data, engine, 0.2, thrust, gimbal)

    body = model.body("fusee").id
    # fusée entière (corps et jambes) : centre de masse et inertie vus par l'articulation libre
    lever = model.site_pos[model.site("moteur").id][2] - (data.subtree_com[body][2] - data.xpos[body][2])
    expected = thrust * np.sin(GIMBAL_MAX) * lever / rotational_inertia(model, data)[axis]
    omega = data.qvel[3:]  # vitesse angulaire, repère de la fusée
    assert omega[axis] < 0
    assert omega[axis] / data.time == pytest.approx(expected, rel=1e-3)
    assert abs(omega[1 - axis]) < 1e-9 and abs(omega[2]) < 1e-9


def test_commands_are_clipped(sim):
    model, data, engine = sim
    engine.apply(data, 10 * T_MAX, [1.0, -1.0])
    assert np.linalg.norm(data.ctrl[engine.actuators][:3]) == pytest.approx(T_MAX)
    engine.apply(data, -5.0, [0, 0])
    assert not data.ctrl.any()


def test_rcs_give_a_pure_torque_in_the_rocket_frame(sim):
    """Moteur éteint, RCS en tangage : la fusée tourne autour de son axe x, sans être poussée."""
    model, data, engine = sim
    body = model.body("fusee").id
    inertia = rotational_inertia(model, data)[0]
    com0 = data.subtree_com[body].copy()
    engine.command(0.0, [0, 0], rcs_torque=[1000.0, 0.0, 0.0])
    engine.push(data)
    while data.time < 0.5:
        mujoco.mj_step(model, data)
    omega = data.qvel[3:6]  # repère de la fusée pour un freejoint
    assert omega[0] == pytest.approx(1000.0 / inertia * 0.5, rel=0.02)
    assert abs(omega[1]) < 1e-6 and abs(omega[2]) < 1e-6
    mujoco.mj_forward(model, data)
    assert data.subtree_com[body][:2] == pytest.approx(com0[:2], abs=1e-6)  # aucune force horizontale

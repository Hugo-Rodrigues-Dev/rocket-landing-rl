"""L'environnement Gymnasium : faire poser la fusée sur la barge.

    env = gymnasium.make("rocket_mathis/RocketLanding-v0", config=EnvConfig(phase=0))

Il assemble la physique (sim/) et les règles de la tâche : départ (start.py), observation et action
(observation/), récompense (reward.py), fins d'épisode (outcomes.py). Les phases du contrat
sont des réglages d'EnvConfig (has_drift, has_fuel, has_rcs, has_waves).
"""

import math

import mujoco
import numpy as np
from gymnasium import spaces
from gymnasium.envs.mujoco import MujocoEnv

from rocket_mathis.env import reward
from rocket_mathis.env.config import EnvConfig
from rocket_mathis.env.observation import action_size, encode, obs_size
from rocket_mathis.env.outcomes import outcome
from rocket_mathis.env.start import sample_start
from rocket_mathis.env.state import State
from rocket_mathis.sim.barge import Barge
from rocket_mathis.sim.engine import GIMBAL_MAX, T_MAX, Engine, G
from rocket_mathis.sim.rocket import Rocket
from rocket_mathis.sim.scene import SCENE_XML
from rocket_mathis.sim.sensors import Sensors
from rocket_mathis.sim.wind import Wind


class RocketLandingEnv(MujocoEnv):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 20}

    def __init__(
        self,
        config: EnvConfig | None = None,
        render_mode: str | None = None,
        width: int = 960,
        height: int = 540,
        camera_name: str = "suivi",
    ):
        self.config = config or EnvConfig()
        timestep = mujoco.MjModel.from_xml_path(str(SCENE_XML)).opt.timestep
        frame_skip = round(self.config.control_dt / timestep)
        self.metadata = {**self.metadata, "render_fps": round(1 / self.config.control_dt)}
        super().__init__(
            str(SCENE_XML),
            frame_skip,
            observation_space=None,
            render_mode=render_mode,
            width=width,
            height=height,
            camera_name=camera_name,
        )
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(obs_size(self.config),), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(action_size(self.config),), dtype=np.float32)

        self.engine = Engine(self.model)
        self.rocket = Rocket(self.model)
        self.barge = Barge(self.model)
        self.sensors = Sensors(self.model, self.rocket, self.barge)
        self.wind = Wind(self.rocket.body)
        self.decision_dt = self.frame_skip * self.model.opt.timestep
        self.max_steps = round(self.config.end.max_time / self.config.control_dt)
        self.fuel = 0.0
        self.ignitions, self._engine_on = 0, False
        self._last_action, self._specific_force = np.zeros(6), np.zeros(3)
        self.touched, self.impact, self.steps = False, {}, 0
        self._full_config = self.config
        self._difficulty = 1.0
        self._mixed_band: float | None = None
        self._start_difficulty = 1.0

    def set_difficulty(self, difficulty: float, mixed_band: float | None = None) -> None:
        """Curriculum : 0 = départ facile, 1 = départ du contrat. Pris en compte au prochain reset.

        mixed_band : la moitié des départs tire sa difficulté dans la tranche haute
        [difficulty − mixed_band, difficulty], l'autre moitié entre 0 et difficulty. L'agent revoit
        des cas faciles sans oublier ce qu'il savait (étape 5, v4), et s'entraîne surtout au niveau
        atteint. `info["start_difficulty"]` permet de juger la tranche haute seule.
        """
        self._difficulty, self._mixed_band = difficulty, mixed_band
        self.config = self._full_config.at_difficulty(difficulty)

    # ------------------------------------------------------------------ reset

    def reset_model(self):
        d = self._difficulty
        if self._mixed_band is not None:
            low = max(0.0, d - self._mixed_band) if self.np_random.uniform() < 0.5 else 0.0
            d = self.np_random.uniform(low, d)
            self.config = self._full_config.at_difficulty(d)
        self._start_difficulty = d
        c = self.config
        qpos, qvel = self.init_qpos.copy(), np.zeros(self.model.nv)
        sample_start(c, self.np_random, qpos, qvel)
        self.barge.reset(c, self.np_random, qpos, qvel)
        self.set_state(qpos, qvel)
        self.wind.reset(c, self.np_random)
        self.wind.apply(c, self.data)

        self.touched, self.impact, self.steps = False, {}, 0
        self.fuel = c.fuel.mass if c.has_fuel else 0.0
        self.ignitions, self._engine_on = 0, False
        self._last_action, self._specific_force = np.zeros(6), np.zeros(3)  # chute libre au départ
        self.rocket.set_fuel(self.model, self.fuel)
        self.engine.apply(self.data, 0.0, np.zeros(2))  # éteint, flamme cachée
        mujoco.mj_forward(self.model, self.data)
        state = self.measure()
        self._phi = reward.potential(c, state, self.deck_relative)
        return encode(c, state)

    # ------------------------------------------------------------------ step

    def step(self, action):
        c = self.config
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        thrust = self.thrust(a[0])
        gimbal = a[1:3] * GIMBAL_MAX
        rcs = a[3:6] * c.rcs_torque if c.has_rcs else None
        if self.touched:  # tout est coupé depuis le contact, comme le Falcon 9 (tuyère au neutre)
            thrust, gimbal, rcs = 0.0, np.zeros(2), None
        self.ignitions += thrust > 0.0 and not self._engine_on
        self._engine_on = thrust > 0.0
        self.engine.command(thrust, gimbal, rcs)
        self.engine.push(self.data)
        fuel_before = self.fuel
        self.barge.update_target(c, self.np_random, c.control_dt)
        self.barge.command(c, self.model, self.data, self.decision_dt)
        self.wind.update(c, self.np_random, self.decision_dt)
        self.wind.apply(c, self.data)
        velocity_before = self.data.qvel[:3].copy()
        events, touched_now = self._simulate(thrust, gimbal, rcs)
        # accéléromètre : accélération moyenne de la décision, moins la gravité
        self._specific_force = (self.data.qvel[:3] - velocity_before) / self.decision_dt + np.array([0, 0, G])
        self._last_action = np.zeros(6)
        self._last_action[: len(a)] = a

        self.steps += 1
        if touched_now:  # durée du vol, du départ au premier contact
            self.impact["touchdown_time"] = self.steps * c.control_dt
        self.rocket.set_fuel(self.model, self.fuel)
        state = self.measure()
        result = outcome(c, state, events, self.touched, self.impact, self.steps, self.max_steps)
        phi_next = reward.potential(c, state, self.deck_relative)
        # Φ calculé aussi en fin d'épisode : finir loin ou de travers coûte, finir posé rapporte.
        # (Avec Φ = 0 imposé à la fin, sortir de la zone loin du pont « encaissait » +|Φ| d'un coup.)
        shaping = float(c.reward.gamma * phi_next - self._phi)
        self._phi = phi_next
        final = float(reward.final_reward(c, result, state, self.impact))
        if touched_now and c.reward.w_touch:
            final += c.reward.w_touch * reward.touch_quality(self.impact)
        settle_time = None
        if result == "landed":  # du premier contact à la fusée immobile
            settle_time = self.steps * c.control_dt - self.impact["touchdown_time"]
            final += reward.efficiency_bonus(c, self.impact["touchdown_time"], settle_time)
        fuel_cost = c.reward.w_fuel * (fuel_before - self.fuel)
        info = {
            "outcome": result or "flying",
            "is_success": result == "landed",
            "distance_to_center": math.hypot(*state.rel_pos[:2]),
            "reward_terms": {"shaping": shaping, "final": final, "fuel": -fuel_cost},
            "start_difficulty": self._start_difficulty,
            **({"fuel_remaining": self.fuel, "ignitions": self.ignitions} if c.has_fuel else {}),
            **self.impact,
        }
        if settle_time is not None:
            info["settle_time"] = settle_time
        if self.render_mode == "human":
            self.render()
        # Le temps limite fait partie de la tâche (contrat) : c'est un échec, visible dans
        # l'observation, jamais une troncature (Pardo et al. 2018, « Time Limits in RL »).
        return encode(c, state), shaping + final - fuel_cost, result is not None, False, info

    def _simulate(self, thrust: float, gimbal: np.ndarray, rcs) -> tuple[dict, bool]:
        """Les sous-pas MuJoCo d'une décision : carburant, contacts, premier contact (moteur coupé).
        Rend (événements crash et eau, premier contact pendant cette décision)."""
        c = self.config
        events = {"crash": False, "water": False}
        burn = thrust * self.model.opt.timestep / (c.fuel.isp * G) if c.has_fuel else 0.0
        vz_before, touched_now = 0.0, False
        if self.sensors.far_from_deck(self.data, self.decision_dt) and burn * self.frame_skip <= self.fuel:
            # Aucun contact possible d'ici la prochaine décision : tous les sous-pas d'un bloc, en C.
            mujoco.mj_step(self.model, self.data, nstep=self.frame_skip)
            self.fuel -= burn * self.frame_skip
            return events, touched_now
        for _ in range(self.frame_skip):
            # vitesse d'impact : celle du bas des pieds par rapport au pont, pas du centre de masse
            # (une fusée qui tourne touche plus ou moins vite). Calculée près du pont seulement.
            if (
                not self.touched
                and self.sensors.relative_position(self.data)[2] < self.barge.deck_margin + 1.0
            ):
                vz_before = self.sensors.relative_velocity(self.data)[2]
            mujoco.mj_step(self.model, self.data)
            if burn > 0.0:
                self.fuel -= burn
                if self.fuel <= 0.0:  # réservoir vide : moteur éteint
                    self.fuel, burn = 0.0, 0.0
                    self.engine.command(0.0, gimbal, rcs)  # les RCS n'en dépendent pas
                    self.engine.push(self.data)
            if self.data.ncon == 0:
                continue
            feet_on_deck, crash, water = self.sensors.contacts(self.data)
            events["crash"] |= crash
            events["water"] |= water
            if feet_on_deck.any() and not self.touched:
                self.touched = touched_now = True
                self.impact = {
                    "impact_speed": vz_before,
                    "impact_tilt_deg": self.rocket.tilt_deg(self.data),
                    "impact_lateral_speed": math.hypot(*self.sensors.relative_velocity(self.data)[:2]),
                    "impact_deck_tilt_deg": math.degrees(self.deck_relative()[0]),
                }
                self.engine.command(0.0, gimbal)
                self.engine.push(self.data)
                burn = 0.0
        return events, touched_now

    # ------------------------------------------------------------------ mesures

    def thrust(self, command: float) -> float:
        """Action [-1, 1] → poussée (N). Phase 2 : éteint sous 0, sinon 60 à 100 % ; réservoir vide = 0.
        Avec engine_hysteresis h : s'allume au-dessus de +h, ne s'éteint qu'en dessous de −h.
        Avec single_burn : une fois allumé, il tourne jusqu'au contact, au moins à la poussée minimale."""
        c = self.config
        if not c.has_fuel:
            return T_MAX * (command + 1) / 2
        if c.single_burn and self.ignitions:
            command = max(command, 0.0)  # ni coupure, ni second allumage (réservoir vide : éteint)
            return (
                0.0 if self.fuel <= 0 else T_MAX * (c.fuel.min_throttle + (1 - c.fuel.min_throttle) * command)
            )
        threshold = -c.engine_hysteresis if self._engine_on else c.engine_hysteresis
        if command < threshold or self.fuel <= 0:
            return 0.0
        return T_MAX * (c.fuel.min_throttle + (1 - c.fuel.min_throttle) * max(command, 0.0))

    def measure(self) -> State:
        """Les mesures de la décision, partagées par l'observation, la récompense et les issues."""
        d, sensors = self.data, self.sensors
        rel_pos = sensors.relative_position(d)
        return State(
            rel_pos=rel_pos,
            rel_vel=sensors.relative_velocity(d),
            v_ref=self.config.reference_velocity(rel_pos),
            feet=sensors.feet_on_deck(d),
            tilt=math.radians(self.rocket.tilt_deg(d)),
            angular_velocity=d.qvel[3:6],
            rocket_rotation=d.xmat[self.rocket.body].reshape(3, 3),
            barge_velocity=self.barge.velocity,
            deck_normal=self.barge.rotation(d)[:, 2],
            deck_omega=self.barge.angular_velocity(d),
            deck_heave_velocity=self.barge.heave_velocity(d),
            time_left=max(0.0, 1.0 - self.steps / self.max_steps),
            fuel=self.fuel,
            specific_force=self._specific_force,
            last_action=self._last_action,
            engine_on=self._engine_on,
        )

    def deck_relative(self) -> tuple[float, float]:
        """(inclinaison, rotation) de la fusée par rapport au pont : pour les termes de contact."""
        return self.sensors.deck_relative(self.data)

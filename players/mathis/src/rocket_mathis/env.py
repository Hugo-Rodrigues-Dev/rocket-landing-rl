"""L'environnement Gymnasium : faire poser la fusée sur la barge.

    env = gymnasium.make("rocket_mathis/RocketLanding-v0", config=EnvConfig(phase=0))

Observation (26 valeurs, 27 avec le carburant, 32 avec les vagues ; float32). Les vecteurs sont
dans le repère de cap : le repère du monde
tourné autour de la verticale pour suivre l'axe x de la fusée (EnvConfig.heading_frame).
    [0:3]   position du bas des pieds par rapport au centre du pont      ÷ 100 m
    [3:6]   vitesse de ce point par rapport à la barge                    ÷ 20 m/s
    [6:9]   axe x de la fusée (colonne de la matrice de rotation)
    [9:12]  axe z de la fusée (son axe : (0, 0, 1) = droite)
    [12:15] vitesse angulaire, repère de la fusée                         ÷ 2 rad/s
    [15:17] vitesse horizontale de la barge                               ÷ 3 m/s
    [17:21] contact de chaque pied avec le pont (0 / 1)
    [21:24] écart de la vitesse [3:6] à la vitesse de référence v_ref     ÷ 10 m/s
    [24]    altitude en échelle log : lisible au mètre près, à 1 m comme à 100 m
    [25]    temps restant (1 → 0) : le temps écoulé est un échec, l'agent doit le voir
    [26]    carburant restant (1 → 0), à partir de la phase 2 seulement
    [27:29] inclinaison du pont : composantes horizontales de sa normale ÷ 0,05 (phase 3)
    [29]    vitesse verticale du pont                                     ÷ 0,5 m/s (phase 3)
    [30:32] vitesse angulaire du pont, composantes horizontales           ÷ 0,05 rad/s (phase 3)

Action (3 valeurs dans [-1, 1], 6 avec les RCS) :
    [0]   poussée     phases 0 et 1 : -1 → 0, +1 → T_MAX
                      phase 2 : < 0 → moteur éteint, 0 → 60 %, +1 → 100 % de T_MAX
    [1:3] tuyère      ± GIMBAL_MAX autour des axes x et y de la fusée
    [3:6] RCS         couples autour des axes x, y et z de la fusée, ± rcs_torque (phase 2)


Récompense : R = γ·Φ(s') − Φ(s) + R_fin (voir EnvConfig). Φ guide à chaque pas vers le champ
de vitesse de référence ; R_fin vaut +100 (+50 au centre) si posée, de −50 à −100 si atterrissage
dur selon la vitesse, −100 pour les autres échecs (temps écoulé compris).
"""

import math
from dataclasses import dataclass

import mujoco
import numpy as np
from gymnasium import spaces
from gymnasium.envs.mujoco import MujocoEnv

from rocket_mathis.config import EnvConfig
from rocket_mathis.engine import GIMBAL_MAX, T_MAX, Engine
from rocket_mathis.scene import DECK_TOP_Z, FEET, SCENE_XML

DECK_HALF = 7.5  # demi-côté du pont (m)
BASE_DEPTH = 6.1  # distance de l'origine de la fusée au bas des pieds (m)
MAX_ACCEL = 40.0  # borne de l'accélération de la fusée (m/s²) : poussée max à vide + g, avec marge

# Disposition de l'observation : nom → (tranche, échelle). `decode` rend les unités physiques.
OBS_LAYOUT = {
    "position": (slice(0, 3), 100.0),
    "velocity": (slice(3, 6), 20.0),
    "x_axis": (slice(6, 9), 1.0),
    "z_axis": (slice(9, 12), 1.0),
    "angular_velocity": (slice(12, 15), 2.0),
    "barge_velocity": (slice(15, 17), 3.0),
    "feet": (slice(17, 21), 1.0),
    "velocity_error": (slice(21, 24), 10.0),
    "log_altitude": (slice(24, 25), 1.0),
    "time_left": (slice(25, 26), 1.0),
    "fuel": (slice(26, 27), 1.0),  # phase 2 et au-delà
    "deck_tilt": (slice(27, 29), 0.05),  # phase 3 et au-delà : ce qu'un capteur du pont mesure
    "deck_heave_velocity": (slice(29, 30), 0.5),
    "deck_angular_velocity": (slice(30, 32), 0.05),
}
OBS_SCALES = np.ones(32)
for _slice, _scale in OBS_LAYOUT.values():
    OBS_SCALES[_slice] = _scale
LOG_ALTITUDE_SCALE = math.log1p(100.0)


G = 9.81


def obs_size(config: EnvConfig) -> int:
    """26 valeurs, 27 avec le carburant (phase 2), 32 avec les vagues (phase 3) : les modèles des
    phases précédentes gardent leur taille d'observation."""
    return 32 if config.has_waves else 27 if config.has_fuel else 26


def action_size(config: EnvConfig) -> int:
    """Poussée et tuyère (3), plus les RCS en tangage, lacet et roulis (6) quand ils existent."""
    return 6 if config.has_rcs else 3


def decode(obs: np.ndarray) -> dict[str, np.ndarray]:
    """Observation → valeurs physiques nommées (m, m/s, rad/s…)."""
    return {name: obs[sl] * scale for name, (sl, scale) in OBS_LAYOUT.items() if sl.stop <= len(obs)}


@dataclass
class _State:
    """Grandeurs dérivées de l'état MuJoCo, calculées une fois par décision."""

    rel_pos: np.ndarray  # bas des pieds − centre du pont (m)
    rel_vel: np.ndarray  # vitesse de ce point par rapport à la barge (m/s)
    v_ref: np.ndarray  # vitesse de référence en ce point (m/s)
    feet: np.ndarray  # pieds posés sur le pont [4]
    tilt: float  # inclinaison (rad)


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

        m = self.model
        self.engine = Engine(m)
        self._body = m.body("fusee").id
        self._base = m.site("base").id
        self._barge_body = m.body("barge").id
        first = m.jnt_dofadr[m.joint("barge_x").id]  # barge_x puis barge_y
        self._barge_dofs = slice(first, first + 2)
        self._deck = m.geom("pont").id
        self._sea = m.geom("mer").id
        self._feet = np.array([m.geom(name).id for name in FEET])
        # géométries de contact de la fusée et de ses jambes (les vérins sont des corps enfants)
        rocket_geoms = np.flatnonzero((m.body_rootid[m.geom_bodyid] == self._body) & (m.geom_contype > 0))
        self._hull = np.setdiff1d(rocket_geoms, self._feet)  # tout sauf les pieds
        self._foot_of = {int(g): i for i, g in enumerate(self._feet)}  # géométrie → numéro du pied
        self._hull_set = {int(g) for g in self._hull}
        self._barge_vel = np.zeros(2)
        # Barge : glissières x et y (phase 1), puis monter-descendre, roulis et tangage (vagues,
        # phase 3). Cinq degrés de liberté et cinq actionneurs, dans cet ordre.
        first = m.jnt_dofadr[m.joint("barge_x").id]
        self._barge_all_dofs = slice(first, first + 5)
        first = m.actuator("barge_x").id
        self._barge_all_actuators = slice(first, first + 5)
        self._full_mass = np.zeros((m.nv, m.nv))
        heave = m.joint("barge_z").id
        self._wave_qpos = slice(m.jnt_qposadr[heave], m.jnt_qposadr[heave] + 3)
        self._wave_dofs = slice(m.jnt_dofadr[heave], m.jnt_dofadr[heave] + 3)
        self._wave_stiffness = m.jnt_stiffness[heave : heave + 3].copy()  # flottaison (scene.xml)
        self._wave_damping = m.dof_damping[self._wave_dofs].copy()
        self._waves = np.zeros((3, 3))  # par axe : amplitude, pulsation, phase
        self._deck_margin = 0.0  # de combien le pont peut dépasser sa hauteur au repos (m)
        self._target_site = m.site("cible").id
        self._roll_joint, self._pitch_joint = m.joint("barge_roulis").id, m.joint("barge_tangage").id
        # Rayon de la fusée autour de son origine, géométries de contact comprises : en dessous de
        # cette distance du pont, un contact devient possible pendant la décision.
        rest = mujoco.MjData(m)  # jambes déployées, fusée droite à l'origine : positions dans son repère
        mujoco.mj_forward(m, rest)
        offsets = rest.geom_xpos[rocket_geoms] - rest.xpos[self._body]
        self._reach = float((np.linalg.norm(offsets, axis=1) + m.geom_rbound[rocket_geoms]).max())
        self._max_steps = round(self.config.max_time / self.config.control_dt)
        self._buf = np.zeros((3, 3))  # tampons de _relative_velocity
        self._dry_mass = float(m.body_mass[self._body])
        self._dry_inertia = m.body_inertia[self._body].copy()
        self._fuel = 0.0
        self._ignitions, self._engine_on = 0, False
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
        c, rng = self.config, self.np_random

        tilt = np.radians(rng.uniform(0, c.max_tilt_deg))
        heading, roll = rng.uniform(0, 2 * np.pi, size=2)
        q_roll = np.array([np.cos(roll / 2), 0, 0, np.sin(roll / 2)])
        axis = np.array([np.cos(heading), np.sin(heading), 0.0])
        q_tilt = np.concatenate([[np.cos(tilt / 2)], np.sin(tilt / 2) * axis])
        quat = np.zeros(4)
        mujoco.mju_mulQuat(quat, q_tilt, q_roll)
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, quat)

        base = np.zeros(3)
        base[:2] = _uniform_disk(rng, c.offset_radius)
        base[2] = DECK_TOP_Z + rng.uniform(*c.altitude)
        qpos = self.init_qpos.copy()
        qpos[:3] = base + rot.reshape(3, 3)[:, 2] * BASE_DEPTH
        qpos[3:7] = quat

        qvel = np.zeros(self.model.nv)
        qvel[:2] = _uniform_disk(rng, c.horizontal_speed)
        qvel[2] = rng.uniform(*c.vertical_speed)
        qvel[3:5] = rng.uniform(-c.max_angular_speed, c.max_angular_speed, size=2)

        self._barge_vel = np.zeros(2)  # barge au centre (qpos des glissières à 0)
        if c.phase >= 1:
            std = c.barge_sigma / np.sqrt(2 * c.barge_theta)  # loi stationnaire du processus
            self._barge_vel = _clip_norm(rng.normal(0, std, size=2), c.barge_max_speed)
        self._barge_target = self._barge_vel.copy()
        qvel[self._barge_dofs] = self._barge_vel
        self._waves[:] = 0.0
        self._deck_margin = 0.0
        if c.has_waves:
            tilt = np.radians(c.wave_tilt_deg)
            periods = [c.wave_heave_period, *rng.uniform(*c.wave_tilt_period, size=2)]
            self._waves[:, 0] = (c.wave_heave, tilt, tilt)
            self._waves[:, 1] = 2 * np.pi / np.array(periods)
            self._waves[:, 2] = rng.uniform(0, 2 * np.pi, size=3)
            self._deck_margin = c.wave_heave + DECK_HALF * math.sqrt(2) * math.sin(tilt)  # coin du pont
        qpos[self._wave_qpos], qvel[self._wave_dofs], _ = self._wave_motion(0.0)
        self.set_state(qpos, qvel)

        self._touched = False
        self._impact = {}
        self._steps = 0
        self._fuel = c.fuel_mass if c.has_fuel else 0.0
        self._ignitions, self._engine_on = 0, False
        self._update_mass()
        self.engine.apply(self.data, 0.0, np.zeros(2))  # éteint, flamme cachée
        mujoco.mj_forward(self.model, self.data)
        state = self._measure()
        self._phi = self._potential(state)
        return self._get_obs(state)

    # ------------------------------------------------------------------ step

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        thrust = self._thrust(a[0])
        gimbal = a[1:3] * GIMBAL_MAX
        rcs = a[3:6] * self.config.rcs_torque if self.config.has_rcs else None

        events = {"crash": False, "water": False}
        if self._touched:
            thrust, rcs = 0.0, None  # tout est coupé depuis le contact, comme le Falcon 9
        self._ignitions += thrust > 0.0 and not self._engine_on
        self._engine_on = thrust > 0.0
        self.engine.command(thrust, gimbal, rcs)
        self.engine.push(self.data)
        fuel_before = self._fuel
        burn = thrust * self.model.opt.timestep / (self.config.isp * G) if self.config.has_fuel else 0.0
        self._update_barge_target(self.config.control_dt)
        self._command_barge()
        vz_before = 0.0
        touched_now = False
        if self._far_from_deck() and burn * self.frame_skip <= self._fuel:
            # Aucun contact possible d'ici la prochaine décision : tous les sous-pas d'un bloc, en C.
            mujoco.mj_step(self.model, self.data, nstep=self.frame_skip)
            self._fuel -= burn * self.frame_skip
        else:
            for _ in range(self.frame_skip):
                # vitesse d'impact : celle du bas des pieds par rapport à la barge, pas du centre de
                # masse (une fusée qui tourne touche plus ou moins vite). Calculée près du pont seulement.
                if not self._touched and self._relative_position()[2] < self._deck_margin + 1.0:
                    vz_before = self._relative_velocity()[2]
                mujoco.mj_step(self.model, self.data)
                if burn > 0.0:
                    self._fuel -= burn
                    if self._fuel <= 0.0:  # réservoir vide : moteur éteint
                        self._fuel, burn = 0.0, 0.0
                        self.engine.command(0.0, gimbal, rcs)  # les RCS n'en dépendent pas
                        self.engine.push(self.data)
                if self.data.ncon == 0:
                    continue

                feet_on_deck, crash, water = self._contacts()
                events["crash"] |= crash
                events["water"] |= water
                if feet_on_deck.any() and not self._touched:
                    self._touched = True
                    self._impact = {
                        "impact_speed": vz_before,
                        "impact_tilt_deg": self._tilt_deg(),
                        "impact_lateral_speed": math.hypot(*self._relative_velocity()[:2]),
                        "impact_deck_tilt_deg": math.degrees(self._deck_relative()[0]),
                    }
                    touched_now = True
                    self.engine.command(0.0, gimbal)
                    self.engine.push(self.data)
                    burn = 0.0

        self._steps += 1
        self._update_mass()
        state = self._measure()
        outcome = self._outcome(events, state)
        shaping, final = self._reward(outcome, state)
        if touched_now and self.config.w_touch:
            final += self.config.w_touch * self._touch_quality()
        fuel_cost = self.config.w_fuel * (fuel_before - self._fuel)
        info = {
            "outcome": outcome or "flying",
            "is_success": outcome == "landed",
            "distance_to_center": math.hypot(*state.rel_pos[:2]),
            "reward_terms": {"shaping": shaping, "final": final, "fuel": -fuel_cost},
            "start_difficulty": self._start_difficulty,
            **({"fuel_remaining": self._fuel, "ignitions": self._ignitions} if self.config.has_fuel else {}),
            **self._impact,
        }
        if self.render_mode == "human":
            self.render()
        # Le temps limite fait partie de la tâche (contrat) : c'est un échec, visible dans
        # l'observation, jamais une troncature (Pardo et al. 2018, « Time Limits in RL »).
        return self._get_obs(state), shaping + final - fuel_cost, outcome is not None, False, info

    # ------------------------------------------------------------------ récompense

    def _potential(self, s: _State) -> float:
        c = self.config
        return (
            -(
                c.w_vel * np.linalg.norm(s.rel_vel - s.v_ref)
                + c.w_pos * np.linalg.norm(s.rel_pos)
                + c.w_tilt * s.tilt
                + c.w_omega * np.linalg.norm(self.data.qvel[3:6])
            )
            + c.w_feet * s.feet.sum()
            - (self._contact_penalty(s) if c.w_deck_tilt or c.w_deck_omega or c.w_drift else 0.0)
        )

    def _deck_relative(self) -> tuple[float, float]:
        """(inclinaison de la fusée par rapport à la normale du pont en rad, norme de sa vitesse
        angulaire par rapport au pont en rad/s)."""
        rocket = self.data.xmat[self._body].reshape(3, 3)
        normal = self.data.xmat[self._barge_body].reshape(3, 3)[:, 2]
        tilt = math.acos(min(1.0, max(-1.0, float(rocket[:, 2] @ normal))))
        omega = rocket @ self.data.qvel[3:6] - self._deck_angular_velocity()
        return tilt, float(np.linalg.norm(omega))

    def _contact_penalty(self, s: _State) -> float:
        """Terme de Φ près du pont : de travers, en rotation ou en glissant par rapport au pont."""
        c = self.config
        ramp = min(max(1.0 - s.rel_pos[2] / c.ref_contact_height, 0.0), 1.0)
        if ramp == 0.0:
            return 0.0
        tilt, omega = self._deck_relative()
        return ramp * (c.w_deck_tilt * tilt + c.w_deck_omega * omega + c.w_drift * math.hypot(*s.rel_vel[:2]))

    def _touch_quality(self) -> float:
        """Qualité du premier contact ∈ [0, 1] : 1 = sans glissement, aligné sur le pont, doux.
        Nulle à 1 m/s de glissement, 5° d'inclinaison relative ou 2 m/s de vitesse verticale."""
        i = self._impact
        return (
            max(0.0, 1.0 - i["impact_lateral_speed"] / 1.0)
            * max(0.0, 1.0 - i["impact_deck_tilt_deg"] / 5.0)
            * max(0.0, 1.0 - abs(i["impact_speed"]) / 2.0)
        )

    def _reward(self, outcome: str | None, s: _State) -> tuple[float, float]:
        """(guidage γ·Φ(s') − Φ(s), récompense de fin)."""
        c = self.config
        # Φ calculé aussi en fin d'épisode : finir loin ou de travers coûte, finir posé rapporte.
        # (Avec Φ = 0 imposé à la fin, sortir de la zone loin du pont « encaissait » +|Φ| d'un coup.)
        phi_next = self._potential(s)
        shaping = c.gamma * phi_next - self._phi
        self._phi = phi_next
        final = 0.0
        if outcome == "landed":
            distance = math.hypot(*s.rel_pos[:2])
            final = c.landed_reward + c.precision_bonus * max(0.0, 1.0 - distance / DECK_HALF)
        elif outcome == "hard_landing":
            excess = -self._impact["impact_speed"] - c.hard_landing_speed
            final = max(c.failure_reward, c.hard_landing_reward + c.hard_landing_slope * excess)
        elif outcome is not None:
            final = c.failure_reward
        return float(shaping), float(final)

    # ------------------------------------------------------------------ état

    def _measure(self) -> _State:
        rel_pos = self._relative_position()
        return _State(
            rel_pos=rel_pos,
            rel_vel=self._relative_velocity(),
            v_ref=self.config.reference_velocity(rel_pos),
            feet=self._feet_on_deck(),
            tilt=math.radians(self._tilt_deg()),
        )

    def _get_obs(self, s: _State) -> np.ndarray:
        rot = self.data.xmat[self._body].reshape(3, 3)
        deck = [self.data.xmat[self._barge_body].reshape(3, 3)[:, 2], self._deck_angular_velocity()]
        vectors = np.stack([s.rel_pos, s.rel_vel, rot[:, 0], rot[:, 2], s.rel_vel - s.v_ref, *deck])
        barge_vel = self._barge_vel
        if self.config.heading_frame:
            # rotation autour de la verticale qui amène l'axe x de la fusée dans le plan (x, z)
            heading = math.atan2(rot[1, 0], rot[0, 0])
            c, sn = math.cos(heading), math.sin(heading)
            to_heading = np.array([[c, sn, 0.0], [-sn, c, 0.0], [0.0, 0.0, 1.0]])
            vectors = vectors @ to_heading.T
            barge_vel = to_heading[:2, :2] @ barge_vel
        rel_pos, rel_vel, x_axis, z_axis, velocity_error, deck_normal, deck_omega = vectors
        altitude = s.rel_pos[2]
        obs = np.concatenate(
            [
                rel_pos,
                rel_vel,
                x_axis,
                z_axis,
                self.data.qvel[3:6],
                barge_vel,
                s.feet,
                velocity_error,
                (math.copysign(math.log1p(abs(altitude)), altitude) / LOG_ALTITUDE_SCALE,),
                (max(0.0, 1.0 - self._steps / self._max_steps),),
                (self._fuel / self.config.fuel_mass,) if self.config.has_fuel else (),
                *(
                    (deck_normal[:2], (self.data.qvel[self._wave_dofs.start],), deck_omega[:2])
                    if self.config.has_waves
                    else ()
                ),
            ]
        )
        return (obs / OBS_SCALES[: len(obs)]).astype(np.float32)

    # ------------------------------------------------------------------ moteur et carburant

    def _thrust(self, command: float) -> float:
        """Action [-1, 1] → poussée (N). Phase 2 : éteint sous 0, sinon 60 à 100 % ; réservoir vide = 0."""
        c = self.config
        if not c.has_fuel:
            return T_MAX * (command + 1) / 2
        if command < 0 or self._fuel <= 0:
            return 0.0
        return T_MAX * (c.min_throttle + (1 - c.min_throttle) * command)

    def _update_mass(self) -> None:
        """Masse = à vide + carburant. Simplification : le carburant est réparti comme la masse à vide
        (centre de masse inchangé, inertie proportionnelle à la masse)."""
        mass = self._dry_mass + self._fuel
        self.model.body_mass[self._body] = mass
        self.model.body_inertia[self._body] = self._dry_inertia * (mass / self._dry_mass)

    def _target(self) -> np.ndarray:
        """Centre de la surface du pont, dans le monde (il monte, descend et bascule en phase 3)."""
        return self.data.site_xpos[self._target_site]

    def _relative_position(self) -> np.ndarray:
        return self.data.site_xpos[self._base] - self._target()

    def _relative_velocity(self) -> np.ndarray:
        """Vitesse du bas des pieds par rapport au point du pont juste en dessous (fonctions C de
        MuJoCo : np.cross est lent). Le pont glisse, monte et descend, et tourne autour de son centre."""
        omega_world, lever, spin = self._buf
        mujoco.mju_mulMatVec(omega_world, self.data.xmat[self._body].reshape(3, 3), self.data.qvel[3:6])
        mujoco.mju_sub3(lever, self.data.site_xpos[self._base], self.data.xpos[self._body])
        mujoco.mju_cross(spin, omega_world, lever)
        v = self.data.qvel[:3] + spin
        v[:2] -= self.data.qvel[self._barge_dofs]
        if self._waves[0, 0] or self._waves[1, 0]:
            v[2] -= self.data.qvel[self._wave_dofs.start]
            mujoco.mju_cross(spin, self._deck_angular_velocity(), self._deck_point_below())
            v -= spin
        return v

    def _deck_point_below(self) -> np.ndarray:
        """Point du pont le plus proche sous la fusée, depuis le centre du pont (monde) : la
        projection du bas des pieds sur le plan du pont, ramenée sur le pont. La vitesse relative se
        mesure par rapport à ce point. Prolonger la rotation du pont jusqu'à la fusée ferait croire,
        à 100 m de haut, à un mouvement de 5 m/s pour une bascule de 0,055 rad/s."""
        rot = self.data.xmat[self._barge_body].reshape(3, 3)
        local = rot.T @ (self.data.site_xpos[self._base] - self._target())
        local[:2] = np.clip(local[:2], -DECK_HALF, DECK_HALF)
        local[2] = 0.0
        return rot @ local

    def _deck_angular_velocity(self) -> np.ndarray:
        """Vitesse angulaire du pont dans le monde : roulis autour de x, puis tangage autour de
        l'axe y déjà tourné par le roulis (articulations appliquées dans l'ordre)."""
        roll, pitch = self.data.qvel[self._wave_dofs][1:]
        return roll * self.data.xaxis[self._roll_joint] + pitch * self.data.xaxis[self._pitch_joint]

    def _tilt_deg(self) -> float:
        return float(np.degrees(np.arccos(np.clip(self.data.xmat[self._body][8], -1.0, 1.0))))

    def _feet_on_deck(self) -> np.ndarray:
        """Capteur de pied : le bas du pied est à moins de 1 cm du pont, au-dessus du pont.

        Un test de contact strict ne suffit pas : posée bien droite, une fusée à 4 pieds peut
        reposer sur 3 pieds avec le quatrième à 2 mm, et ne serait jamais déclarée « posée ».
        """
        rot = self.data.xmat[self._barge_body].reshape(3, 3)
        rel = (self.data.geom_xpos[self._feet] - self.data.xpos[self._barge_body]) @ rot  # repère barge
        bottom = rel[:, 2] - self.model.geom_size[self._feet, 0] - DECK_TOP_Z
        over_deck = np.abs(rel[:, :2]).max(axis=1) <= DECK_HALF
        return over_deck & (bottom < 0.01)

    def _contacts(self):
        """(pieds sur le pont [4], crash, à l'eau) d'après les contacts du pas courant.

        Appelée à chaque sous-pas une fois la fusée posée : écrite pour aller vite (paires d'entiers
        Python, tables précalculées). L'ancienne version, avec un ensemble construit par contact,
        prenait plus de la moitié du temps d'une évaluation.
        """
        feet, crash, water = [False] * 4, False, False
        deck, sea = self._deck, self._sea
        for g1, g2 in self.data.contact.geom.tolist():
            if g1 == deck or g1 == sea:
                ground, other = g1, g2
            elif g2 == deck or g2 == sea:
                ground, other = g2, g1
            else:
                continue
            foot = self._foot_of.get(other)
            if foot is None:
                crash |= other in self._hull_set
            elif ground == deck:
                feet[foot] = True
            else:
                water = True
        return np.array(feet), crash, water

    def _outcome(self, events, s: _State) -> str | None:
        c = self.config
        if events["crash"]:
            return "crash"
        rel = s.rel_pos
        below_deck = rel[2] < -0.5 and np.abs(rel[:2]).max() > DECK_HALF
        if events["water"] or below_deck:
            return "water"
        if self._touched and self._impact["impact_speed"] < -c.hard_landing_speed:
            return "hard_landing"
        if (
            s.feet.all()
            and np.linalg.norm(s.rel_vel) < c.landed_speed
            and np.linalg.norm(self.data.qvel[3:6]) < c.landed_angular_speed
        ):
            return "landed"
        if (
            np.linalg.norm(rel[:2]) > c.max_distance
            or rel[2] > c.max_altitude
            or s.tilt > math.radians(c.max_flight_tilt_deg)
        ):
            return "out_of_bounds"
        # Posée juste avant la limite : on laisse 2 s à la fusée pour se stabiliser.
        settle = round(2.0 / c.control_dt) if self._touched else 0
        if self._steps >= self._max_steps + settle:
            return "timeout"
        return None

    # ------------------------------------------------------------------ barge

    def _update_barge_target(self, dt: float):
        """Vitesse visée de la barge : processus d'Ornstein-Uhlenbeck, tiré une fois par décision."""
        c = self.config
        if c.phase >= 1:
            noise = self.np_random.normal(size=2)
            v = (
                self._barge_target
                - c.barge_theta * self._barge_target * dt
                + c.barge_sigma * np.sqrt(dt) * noise
            )
            self._barge_target = _clip_norm(v, c.barge_max_speed)

    def _wave_motion(self, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Position, vitesse et accélération des vagues (monter-descendre, roulis, tangage) à t."""
        amplitude, omega, phase = self._waves.T
        angle = omega * t + phase
        return (
            amplitude * np.sin(angle),
            amplitude * omega * np.cos(angle),
            -amplitude * omega**2 * np.sin(angle),
        )

    def _command_barge(self):
        """Mouvement de la barge pendant la décision, par ses cinq actionneurs.

        - Dérive (phase 1) : la barge rejoint la vitesse visée avec une accélération limitée,
          constante pendant la décision. Sa vitesse horizontale est réimposée à chaque décision :
          la fusée qui se pose ne doit pas pousser la barge.
        - Vagues (phase 3) : accélération du milieu de la décision, plus de quoi tenir contre le
          rappel de la flottaison (raideur et amortissement de scene.xml). Ce rappel ramène lui-même
          le pont vers la vague s'il s'en écarte, par exemple sous le poids de la fusée posée
          (quelques mm, comme un vrai navire). On ne réimpose jamais leur position : un saut de
          quelques mm sous une fusée posée la ferait rebondir. Avant la phase 3, la vague est nulle.

        Les forces viennent de la matrice de masse de la barge entière : son centre de masse est
        1 m sous le pivot du roulis et du tangage, la faire basculer la pousse aussi sur le côté.
        Axe par axe, le tangage suivait la vague à 4 % près seulement.
        """
        dt = self.frame_skip * self.model.opt.timestep
        dv = _clip_norm(self._barge_target - self._barge_vel, self.config.barge_max_accel * dt)
        self.data.qvel[self._barge_dofs] = self._barge_vel
        self._barge_vel = self._barge_vel + dv
        position, velocity, acceleration = self._wave_motion(self.data.time + dt / 2)
        mujoco.mj_fullM(self.model, self.data, self._full_mass)
        mass = self._full_mass[self._barge_all_dofs, self._barge_all_dofs]
        force = mass @ np.concatenate([dv / dt, acceleration])
        force[2:] += self._wave_stiffness * position + self._wave_damping * velocity
        self.data.ctrl[self._barge_all_actuators] = force

    def _far_from_deck(self) -> bool:
        """Vrai si aucun contact n'est possible avant la prochaine décision, ni la vitesse d'impact
        à mesurer : la fusée reste plus haut que 1 m au-dessus du pont (vagues comprises) même en
        accélérant au maximum."""
        dt = self.frame_skip * self.model.opt.timestep
        travel = (abs(self.data.qvel[2]) + MAX_ACCEL * dt) * dt
        return self.data.xpos[self._body, 2] - self._reach - travel > DECK_TOP_Z + self._deck_margin + 1.0


def _uniform_disk(rng: np.random.Generator, radius: float) -> np.ndarray:
    r = radius * np.sqrt(rng.uniform())
    angle = rng.uniform(0, 2 * np.pi)
    return r * np.array([np.cos(angle), np.sin(angle)])


def _clip_norm(v: np.ndarray, max_norm: float) -> np.ndarray:
    norm = np.linalg.norm(v)
    return v * (max_norm / norm) if norm > max_norm else v

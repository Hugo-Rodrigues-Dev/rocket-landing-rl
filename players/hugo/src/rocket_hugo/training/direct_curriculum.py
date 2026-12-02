"""Apprentissage direct : départs graduels et récompense de trajectoire."""

from math import acos, exp, radians, sqrt

import gymnasium as gym
import numpy as np

from rocket_hugo.simulation.env import RocketLandingEnv, StartRanges
from rocket_hugo.simulation.phase2_env import FuelBargeEnv
from rocket_hugo.simulation.phases import PHASES
from rocket_hugo.simulation.vertical import MAX_THRUST_N

LEVELS = (
    StartRanges((0.08, 0.25), 0.4, (-0.65, -0.25), 0.12, 1),
    StartRanges((0.25, 1.2), 0.8, (-0.9, -0.3), 0.25, 2),
    StartRanges((1, 4), 1.7, (-1.5, -0.4), 0.5, 3),
    StartRanges((3, 12), 3.5, (-2.5, -0.6), 0.8, 4),
    StartRanges((10, 28), 6.0, (-4, -1.5), 1, 5),
    StartRanges((22, 52), 12, (-7, -3), 1.7, 7),
    StartRanges((45, 85), 21, (-10, -4), 2.4, 9),
    RocketLandingEnv.start_ranges,
)
APPROACH_LEVELS = (
    StartRanges((80, 120), 2, (-10, -6), 0.3, 2),
    StartRanges((80, 120), 7, (-12, -6), 1.0, 4),
    StartRanges((80, 120), 15, (-14, -5), 2.0, 7),
    RocketLandingEnv.start_ranges,
)
HIGH_BRAKING_START = StartRanges((80, 120), 15, (-15, -5), 2.0, 8)
BRAKING_LEVELS = (
    StartRanges((1, 4), 0.8, (-2.0, -0.5), 0.25, 2),
    StartRanges((2, 8), 1.2, (-3.0, -0.6), 0.35, 3),
    StartRanges((5, 15), 2, (-4.5, -1), 0.5, 4),
    StartRanges((12, 32), 3.5, (-6, -2), 0.75, 5),
    StartRanges((25, 60), 5, (-8, -4), 1.0, 6),
    StartRanges((50, 100), 8, (-11, -5), 1.5, 7),
    HIGH_BRAKING_START,
    RocketLandingEnv.start_ranges,
)
MOVING_DECK_PRACTICE_START = StartRanges((0.35, 1.5), 1.5, (-0.65, -0.15), 0.25, 4)
MOVING_DECK_PRACTICE_SHARE = 0.4
CURRICULUM_SEEDS = range(7600, 7620)
GIMBAL_FRACTION = 0.3
REFERENCE_GAMMA = 0.995
CONE_GAMMA = 0.999
DIRECT_FEATURES = 15


# Convertit les sorties du réseau en poussée et en deux commandes de tuyère bornées.
def direct_command(action):
    thrust, x, y, *rcs = action
    return thrust, GIMBAL_FRACTION * x, GIMBAL_FRACTION * y, *rcs


# Reconnaît l'encodage augmenté à partir de la taille du réseau chargé.
def uses_deck_velocity(shape, phase):
    return phase >= 3 or (phase in (1, 2) and shape == (DIRECT_FEATURES + 2 + (phase == 2),))


# Encode les mesures horizontales dans le repère fusée, indépendamment de son roulis initial.
def direct_observation(observation, *, observe_deck_velocity=False):
    x_axis, z_axis = observation[6:9], observation[9:12]
    y_axis = np.cross(z_axis, x_axis)
    # Le réseau voit l'altitude et la vitesse en unités adaptées aux départs bas et hauts.
    body_horizontal = np.array((x_axis[:2], y_axis[:2]))
    deck_velocity = body_horizontal @ observation[19:21] if observe_deck_velocity else ()
    return np.array(
        (
            np.log1p(max(0, observation[2] * 100)) / 3,
            observation[5] * 4,
            *(body_horizontal @ observation[:2] * 10),
            *(body_horizontal @ observation[3:5] * 4),
            x_axis[2] * 5,
            y_axis[2] * 5,
            *(observation[12:15] * 4),
            *observation[15:19],
            *deck_velocity,
            # Carburant, puis mesures de houle et de vent selon la phase.
            *observation[21:],
        ),
        dtype=np.float32,
    )


# Mesure la qualité instantanée du vol. La consigne de vitesse sert au score, pas aux commandes.
def flight_cost(observation):
    height = max(0, float(observation[2]) * 100)
    displacement = observation[:2] * 100
    speed = observation[3:6] * 20
    desired_xy = -0.45 * displacement
    desired_xy *= min(1.0, 4.0 / max(1e-8, np.linalg.norm(desired_xy)))
    desired_z = -np.clip(0.7 * height, 0.35, 10.0)
    return (
        0.09 * abs(speed[2] - desired_z)
        + 0.15 * np.linalg.norm(speed[:2] - desired_xy)
        + 0.55 * (1 - observation[11])
        + 0.08 * np.linalg.norm(observation[12:15] * 2)
    )


# Pénalise l'angle de la fusée et la vitesse à laquelle elle bascule en tangage ou lacet.
def attitude_cost(observation):
    angle = acos(float(np.clip(observation[11], -1, 1)))
    rotation = np.linalg.norm(observation[12:14] * 2)
    # Jusqu'à 12°, l'agent a de la marge pour diriger sa poussée vers la barge.
    excess = max(0, angle - radians(12))
    return 0.8 * angle**2 + 8.0 * excess**2 + 0.25 * rotation**2


# Reprend les poids du potentiel de Mathis dans les unités des observations Hugo.
def landing_potential(observation):
    tilt_rad = acos(float(np.clip(observation[11], -1, 1)))
    return (
        -0.5 * np.linalg.norm(observation[:3] * 100)
        - np.linalg.norm(observation[3:6] * 20)
        - 10 * tilt_rad
        - 5 * np.linalg.norm(observation[12:15] * 2)
        + 2.5 * np.sum(observation[15:19])
    )


# Évalue la vitesse par rapport au pont. Hors du cône, la descente cible diminue jusqu'à zéro.
def cone_potential(observation):
    offset = observation[:2] * 100
    distance = np.linalg.norm(offset)
    altitude = max(0.0, float(observation[2]) * 100)
    clearance = altitude - 1.5 * max(0.0, distance - 2.0)
    target = np.empty(3)
    target[:2] = -offset * min(0.3, 6.0 / max(distance, 1e-6))
    target[2] = -np.clip(0.25 * clearance, 0.6, 15.0) if clearance >= 0 else -max(0.0, 0.6 + 0.25 * clearance)
    # Remplace la pénalité de vitesse nulle du potentiel historique par l'écart à cette cible.
    velocity = observation[3:6] * 20
    return landing_potential(observation) + np.linalg.norm(velocity) - np.linalg.norm(velocity - target)


# Donne un score à l'approche : convergence horizontale, freinage et tenue de l'axe.
def approach_reward(previous, current):
    height = max(0, float(current[2]) * 100)
    offset = current[:2] * 100
    speed = current[3:6] * 20
    distance = np.linalg.norm(offset)
    # Le score attend un recentrage rapide en hauteur et une translation faible près du pont.
    target_xy = -offset * min(0.45, 5 / max(distance, 1e-6))
    target_z = -min(9.0, 0.45 + 0.65 * height)
    horizontal_error = np.linalg.norm(speed[:2] - target_xy)
    vertical_error = abs(speed[2] - target_z)
    control_cost = (horizontal_error / 2.5) ** 2 + (vertical_error / 3.0) ** 2
    progress = np.linalg.norm(previous[:2] * 100) - distance
    # Un bon état rapporte à chaque pas. La dérive et le stationnaire en hauteur coûtent.
    proximity = max(0, 1 - height / 32)
    missed_deck = proximity * min(distance / 12, 2)
    return (
        0.65 * exp(-control_cost - 1.5 * attitude_cost(current)) - 0.25 + 0.15 * progress - 0.35 * missed_deck
    )


# Pénalise la vitesse de descente excessive dans les 15 derniers mètres au-dessus du pont.
def impact_cost(observation, info):
    if info["outcome"] == "hard_landing":
        impact = abs(info.get("hard_impact_vertical_m_s") or info["impact_vertical_m_s"] or 0)
        return 12.0 + 2 * min(8.0, max(0.0, impact - 2))
    if info["outcome"] != "flying" or info["impact_vertical_m_s"] is not None:
        return 0.0
    height = max(0.0, float(observation[2]) * 100)
    if height >= 15.0 or info["distance_to_center_m"] > 9.0:
        return 0.0
    descent = -float(observation[5]) * 20
    speed_limit = sqrt(1.2**2 + 2 * 1.3 * height)
    excess = max(0.0, descent - speed_limit)
    return 0.3 * min(8.0, excess**2)


# Avant le contact, pénalise les remontées et le retard en altitude.
# Après le contact, favorise la stabilisation sur les pieds.
def finish_cost(observation, time_s, has_contact, thrust):
    if has_contact:
        missing_feet = 1 - float(np.mean(observation[15:19]))
        return 0.3 * missing_feet + 0.3 * (thrust + 1) / 2
    height = float(observation[2]) * 100
    ascent = float(observation[5]) * 20
    lateness = max(0.0, (time_s - 12.0) / 18.0)
    return 0.18 * float(np.clip(ascent, 0, 2)) + 0.4 * lateness * float(np.clip(height / 30, 0, 1))


# Rend l'attente coûteuse quand la fusée est basse et déjà au-dessus du pont.
def touchdown_cost(observation, distance_m):
    if observation[2] >= 0.1:
        return 0.0
    descent_m_s = -float(observation[5]) * 20
    slow_descent = float(np.clip(1.0 - descent_m_s / 0.8, 0, 1))
    proximity = max(0.0, 1.0 - distance_m / 12.0)
    return 0.5 * slow_descent * proximity


# Accentue les écarts de vitesse avec le pont après le premier contact.
def settle_cost(observation):
    relative_speed = min(3.0, float(np.linalg.norm(observation[3:6])) * 20)
    angular_speed = min(2.0, float(np.linalg.norm(observation[12:15])) * 2)
    unsupported_fraction = 1.0 - float(np.mean(observation[15:19]))
    return 0.15 * relative_speed + 0.2 * angular_speed + 0.2 * unsupported_fraction


# Réduit le saut de difficulté entre deux départs de développement sans changer la dynamique.
def interpolate_start(level, fraction, levels=LEVELS):
    hard = levels[level]
    if level == 0 or fraction == 1:
        return hard
    return blend_start(levels[level - 1], hard, fraction)


# Interpole deux distributions sans toucher aux critères de pose ni à la physique.
def blend_start(easy, hard, fraction):
    # Interpole les bornes dans les unités du contrat.
    def blend(a, b):
        return a + fraction * (b - a)

    return StartRanges(
        tuple(blend(a, b) for a, b in zip(easy.height_m, hard.height_m, strict=True)),
        blend(easy.offset_m, hard.offset_m),
        tuple(blend(a, b) for a, b in zip(easy.vertical_m_s, hard.vertical_m_s, strict=True)),
        blend(easy.lateral_m_s, hard.lateral_m_s),
        blend(easy.tilt_deg, hard.tilt_deg),
    )


REFERENCE_START = StartRanges((2.0, 6.0), 1.0, (-1.5, -0.5), 0.2, 1.0)
REFERENCE_LEVELS = tuple(
    blend_start(REFERENCE_START, RocketLandingEnv.start_ranges, step / 20) for step in range(20)
) + (RocketLandingEnv.start_ranges,)
CONE_LEVELS = REFERENCE_LEVELS[::2]


# Le réseau produit les trois commandes. Le seul réglage des actions est une échelle de tuyère fixe.
class DirectCurriculum(gym.Wrapper):
    # En entraînement, la promotion change la distribution au prochain reset.
    def __init__(
        self,
        level,
        *,
        phase=0,
        legacy_phase2=False,
        fuel_cost=0.0,
        mix_previous=False,
        contact_focus=False,
        brake_focus=False,
        attitude_focus=False,
        finish_focus=False,
        settle_focus=False,
        touchdown_focus=False,
        impact_focus=False,
        approach=False,
        braking=False,
        reference=False,
        cone_guidance=False,
        high_starts=False,
        moving_deck_practice=False,
        observe_deck_velocity=False,
        moving_deck_practice_share=MOVING_DECK_PRACTICE_SHARE,
        blend=1.0,
    ):
        if moving_deck_practice and phase != 1:
            raise ValueError("L'exercice d'appui sur barge mobile est réservé à la phase 1.")
        if observe_deck_velocity and phase == 0:
            raise ValueError("La vitesse du pont doit être mesurée dans une phase à barge mobile.")
        environment = FuelBargeEnv if phase == 2 and legacy_phase2 else PHASES[phase].environment
        super().__init__(environment())
        self.fuel_cost = fuel_cost
        self.observe_deck_velocity = observe_deck_velocity or phase >= 3
        self.phase = phase
        size = DIRECT_FEATURES + max(0, self.env.observation_space.shape[0] - 21)
        if self.observe_deck_velocity:
            size += 2
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(size,), dtype=np.float32)
        self.level = level
        self.blend = blend
        self.mix_previous = mix_previous
        self.high_starts = high_starts
        self.moving_deck_practice = moving_deck_practice
        self.moving_deck_practice_share = moving_deck_practice_share
        self.contact_focus = contact_focus
        self.brake_focus = brake_focus
        self.attitude_focus = attitude_focus
        self.finish_focus = finish_focus
        self.settle_focus = settle_focus
        self.touchdown_focus = touchdown_focus
        self.impact_focus = impact_focus
        self.approach = approach or braking
        self.reference = reference or cone_guidance
        self.cone_guidance = cone_guidance
        self.gamma = CONE_GAMMA if cone_guidance else REFERENCE_GAMMA
        self.levels = BRAKING_LEVELS if braking else APPROACH_LEVELS if approach else LEVELS
        if reference:
            self.levels = REFERENCE_LEVELS
        if cone_guidance:
            self.levels = CONE_LEVELS
        self.touched = False

    # Tire un départ du niveau courant, avec parfois un niveau plus facile pour conserver les acquis.
    def reset(self, *, seed=None, options=None):
        if seed is not None and self.phase >= 3:
            self.env.np_random, _ = gym.utils.seeding.np_random(seed)
        elif seed is not None:
            self.env.reset(seed=seed, options={"start": "vertical"})
        if (
            self.moving_deck_practice
            and options is None
            and self.env.np_random.random() < self.moving_deck_practice_share
        ):
            self.env.start_ranges = MOVING_DECK_PRACTICE_START
            return self._reset_observation({"moving_deck_start": True})
        if self.cone_guidance:
            ranges = interpolate_start(self.level, self.blend, self.levels)
            # Seul l'entraînement mélange des départs. La promotion teste la borne haute seule.
            if self.mix_previous and self.level > 0 and self.env.np_random.random() < 0.5:
                ranges = blend_start(self.levels[0], ranges, self.env.np_random.random())
            self.env.start_ranges = ranges
            return self._reset_observation(options)
        # Avant le palier de haute altitude, réserve 10 % des vols à un départ à 80–120 m.
        high_share = 0.1 if self.high_starts and self.level < len(BRAKING_LEVELS) - 2 else 0.0
        draw = self.env.np_random.random() if high_share or (self.mix_previous and self.level > 0) else 1.0
        if draw < high_share:
            self.env.start_ranges = HIGH_BRAKING_START
        elif self.mix_previous and self.level > 0 and draw < high_share + 0.15:
            self.env.start_ranges = self.levels[self.level - 1]
        else:
            self.env.start_ranges = interpolate_start(self.level, self.blend, self.levels)
        return self._reset_observation(options)

    # Prépare les mêmes observations et compteurs pour les deux distributions de départ.
    def _reset_observation(self, options):
        raw, info = self.env.reset(options=options)
        return self._start_observation(raw, info)

    # Démarre la récompense et la télémétrie depuis un état initial déjà installé dans le simulateur.
    def _start_observation(self, raw, info):
        self.raw = raw
        self.potential = self._potential(raw) if self.reference else 0.0
        self.peak_tilt_deg = float(np.degrees(acos(float(np.clip(raw[11], -1, 1)))))
        self.touched = False
        return direct_observation(raw, observe_deck_velocity=self.observe_deck_velocity), info

    # Sélectionne le potentiel sans modifier les observations ni les actions du réseau.
    def _potential(self, raw):
        return cone_potential(raw) if self.cone_guidance else landing_potential(raw)

    # Applique la commande brute normalisée puis récompense l'approche et l'issue.
    def step(self, action):
        command = direct_command(action)
        thrust = command[0]
        previous = self.raw
        fuel_before = self.env.fuel_kg if self.fuel_cost else 0.0
        self.raw, _, terminated, truncated, info = self.env.step(command)
        if "thrust_n" in info:
            thrust = 2 * info["thrust_n"] / MAX_THRUST_N - 1
        angle = float(np.degrees(acos(float(np.clip(self.raw[11], -1, 1)))))
        self.peak_tilt_deg = max(self.peak_tilt_deg, angle)
        info["peak_tilt_deg"] = self.peak_tilt_deg
        if self.reference:
            # Garde la mesure réelle en fin de vol. Remettre le potentiel à zéro
            # pourrait donner des points à une fusée qui sort de zone loin du pont.
            potential = self._potential(self.raw)
            reward = self.gamma * potential - self.potential
            self.potential = potential
            if not self.cone_guidance:
                reward -= 0.1
            if info["is_success"]:
                reward += 100 + 50 * max(0, 1 - info["distance_to_center_m"] / 7.5)
            elif self.cone_guidance and info["outcome"] == "hard_landing":
                impact = info["hard_impact_vertical_m_s"]
                reward -= min(100, 50 + 10 * max(0.0, abs(impact) - 2.0))
            elif terminated or truncated:
                reward -= 100
            elif self.cone_guidance and info["impact_vertical_m_s"] is not None:
                # Le réseau apprend à relâcher les gaz au contact. L'action reste appliquée.
                reward -= finish_cost(self.raw, info["time_s"], True, thrust) + settle_cost(self.raw)
        elif self.approach:
            if info["is_success"]:
                reward = 45.0
            elif terminated or truncated:
                # Distingue une descente trop rapide sur le pont d'une descente dans l'eau.
                impact = info["impact_vertical_m_s"]
                contact_score = 18.0 * exp(-abs(impact) / 5) if impact is not None else 0
                reward = -35.0 - 0.4 * min(info["distance_to_center_m"], 50.0) + contact_score
            else:
                reward = approach_reward(previous, self.raw)
        elif info["is_success"]:
            reward = 20.0 - abs(info["impact_vertical_m_s"] or 0.0)
        elif terminated or truncated:
            reward = -20.0
        else:
            reward = -0.02 - min(2.0, flight_cost(self.raw))
        if self.brake_focus and not (terminated or truncated):
            height = max(0.0, float(self.raw[2]) * 100)
            descent = -float(self.raw[5]) * 20
            # Pénalise une descente qui exigerait un freinage brutal dans la hauteur restante.
            comfortable_speed = sqrt(0.6**2 + 2 * 1.6 * height)
            reward -= 0.5 * min(4.0, max(0.0, descent - comfortable_speed))
        if self.attitude_focus:
            reward -= attitude_cost(self.raw)
            if not (terminated or truncated):
                # Valorise une descente maîtrisée. Rester en vol stationnaire ne rapporte rien.
                reward += 0.5 * float(np.clip(-2 * self.raw[5], 0, 1))
            elif info["outcome"] == "out_of_bounds" and angle >= 60.0:
                reward -= 20.0
        if self.finish_focus and not (terminated or truncated):
            reward -= finish_cost(self.raw, info["time_s"], info["impact_vertical_m_s"] is not None, thrust)
        if self.touchdown_focus and info["impact_vertical_m_s"] is None and not (terminated or truncated):
            reward -= touchdown_cost(self.raw, info["distance_to_center_m"])
        if self.settle_focus and info["impact_vertical_m_s"] is not None and not (terminated or truncated):
            reward -= settle_cost(self.raw)
        if self.impact_focus:
            reward -= impact_cost(self.raw, info)
        if self.contact_focus:
            impact = info["impact_vertical_m_s"]
            if not self.touched and impact is not None:
                self.touched = True
                if abs(impact) < 2:
                    reward += 3 * (1 - abs(impact) / 2)
            if self.touched and not (terminated or truncated):
                # Après contact, dépenser de la poussée et prolonger l'épisode coûtent des points.
                # Cette pénalité ne change jamais la commande choisie par le réseau.
                reward -= 0.1 + 0.25 * (thrust + 1) / 2
        if self.fuel_cost:
            reward -= self.fuel_cost * (fuel_before - self.env.fuel_kg)
        obs = direct_observation(self.raw, observe_deck_velocity=self.observe_deck_velocity)
        return obs, float(reward), terminated, truncated, info

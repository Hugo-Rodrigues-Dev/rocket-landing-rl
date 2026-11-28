"""Apprentissage direct de la phase 0 : départs graduels et récompense de trajectoire."""

from math import acos, exp, radians, sqrt

import gymnasium as gym
import numpy as np

from rocket_hugo.env import RocketLandingEnv, StartRanges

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
BRAKING_LEVELS = (
    StartRanges((1, 4), 0.8, (-2.0, -0.5), 0.25, 2),
    StartRanges((2, 8), 1.2, (-3.0, -0.6), 0.35, 3),
    StartRanges((5, 15), 2, (-4.5, -1), 0.5, 4),
    StartRanges((12, 32), 3.5, (-6, -2), 0.75, 5),
    StartRanges((25, 60), 5, (-8, -4), 1.0, 6),
    StartRanges((50, 100), 8, (-11, -5), 1.5, 7),
    StartRanges((80, 120), 15, (-15, -5), 2.0, 8),
    RocketLandingEnv.start_ranges,
)
CURRICULUM_SEEDS = range(7600, 7620)
GIMBAL_FRACTION = 0.3
REFERENCE_GAMMA = 0.995


# Convertit les sorties du réseau en poussée et en deux commandes de tuyère bornées.
def direct_command(action):
    thrust, x, y = action
    return thrust, GIMBAL_FRACTION * x, GIMBAL_FRACTION * y


# Encode les mesures horizontales dans le repère fusée, indépendamment de son roulis initial.
def direct_observation(observation):
    x_axis, z_axis = observation[6:9], observation[9:12]
    y_axis = np.cross(z_axis, x_axis)
    # Le réseau voit l'altitude et la vitesse en unités adaptées aux départs bas et hauts.
    body_horizontal = np.array((x_axis[:2], y_axis[:2]))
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


# Le réseau produit les trois commandes. Le seul réglage des actions est une échelle de tuyère fixe.
class DirectCurriculum(gym.Wrapper):
    # En entraînement, la promotion change la distribution au prochain reset.
    def __init__(
        self,
        level,
        *,
        mix_previous=False,
        contact_focus=False,
        brake_focus=False,
        attitude_focus=False,
        approach=False,
        braking=False,
        reference=False,
        blend=1.0,
    ):
        super().__init__(RocketLandingEnv())
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(15,), dtype=np.float32)
        self.level = level
        self.blend = blend
        self.mix_previous = mix_previous
        self.contact_focus = contact_focus
        self.brake_focus = brake_focus
        self.attitude_focus = attitude_focus
        self.approach = approach or braking
        self.reference = reference
        self.levels = BRAKING_LEVELS if braking else APPROACH_LEVELS if approach else LEVELS
        if reference:
            self.levels = REFERENCE_LEVELS
        self.touched = False

    # Tire un départ du niveau courant, avec parfois un niveau plus facile pour conserver les acquis.
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.env.reset(seed=seed, options={"start": "vertical"})
        use_previous = self.mix_previous and self.level > 0 and self.env.np_random.random() < 0.15
        self.env.start_ranges = (
            self.levels[self.level - 1]
            if use_previous
            else interpolate_start(self.level, self.blend, self.levels)
        )
        raw, info = self.env.reset(options=options)
        self.raw = raw
        self.potential = landing_potential(raw) if self.reference else 0.0
        self.peak_tilt_deg = float(np.degrees(acos(float(np.clip(raw[11], -1, 1)))))
        self.touched = False
        return direct_observation(raw), info

    # Applique la commande brute normalisée puis récompense l'approche et l'issue.
    def step(self, action):
        command = direct_command(action)
        thrust = command[0]
        previous = self.raw
        self.raw, _, terminated, truncated, info = self.env.step(command)
        angle = float(np.degrees(acos(float(np.clip(self.raw[11], -1, 1)))))
        self.peak_tilt_deg = max(self.peak_tilt_deg, angle)
        info["peak_tilt_deg"] = self.peak_tilt_deg
        if self.reference:
            # Garde la mesure réelle en fin de vol. Remettre le potentiel à zéro
            # pourrait donner des points à une fusée qui sort de zone loin du pont.
            potential = landing_potential(self.raw)
            reward = REFERENCE_GAMMA * potential - self.potential - 0.1
            self.potential = potential
            if info["is_success"]:
                reward += 100 + 50 * max(0, 1 - info["distance_to_center_m"] / 7.5)
            elif terminated or truncated:
                reward -= 100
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
        return direct_observation(self.raw), float(reward), terminated, truncated, info

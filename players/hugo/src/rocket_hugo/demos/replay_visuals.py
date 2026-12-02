"""Télémétrie et effets purement visuels des rejeux Hugo."""

import json
from math import acos, degrees

import mujoco
import numpy as np

from rocket_hugo.simulation.vertical import MAX_THRUST_N

OUTCOMES = {
    "flying": "En vol",
    "landed": "Posee",
    "hard_landing": "Impact dur",
    "crash": "Corps touche",
    "water": "A l'eau",
    "out_of_bounds": "Hors zone",
    "timeout": "Temps ecoule",
}


# Lit la dernière force réellement appliquée au corps, en newtons dans le repère monde.
def engine_force(env):
    rocket = env.model.body("rocket").id
    return env.data.xfrc_applied[rocket, :3]


# Ajoute deux volumes lumineux au rendu, le long du jet opposé à la force du moteur.
def draw_flame(scene, env, force):
    thrust = float(np.linalg.norm(force))
    if thrust <= 1e-6 or scene.ngeom + 2 > scene.maxgeom:
        return
    fraction = min(thrust / MAX_THRUST_N, 1.0)
    jet = -force / thrust
    nozzle = env.data.site("nozzle").xpos
    length = 1.3 + 4.7 * fraction
    quaternion, rotation = np.empty(4), np.empty(9)
    mujoco.mju_quatZ2Vec(quaternion, jet)
    mujoco.mju_quat2Mat(rotation, quaternion)
    for scale, width, color in (
        (1.0, 0.48, (1.0, 0.28, 0.03, 0.82)),
        (0.56, 0.28, (1.0, 0.86, 0.32, 1.0)),
    ):
        half_length = length * scale / 2
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            geom,
            mujoco.mjtGeom.mjGEOM_ELLIPSOID,
            np.array((width, width, half_length)),
            nozzle + half_length * jet,
            rotation,
            np.array(color, dtype=np.float32),
        )
        geom.emission = 1
        scene.ngeom += 1


# Formate les mêmes mesures pour le visualiseur interactif et la capture.
def telemetry_rows(mode, obs, action, info, thrust_n, *, paused=False):
    tilt = degrees(acos(float(np.clip(obs[11], -1, 1))))
    status = OUTCOMES[info["outcome"]]
    if paused and info["outcome"] == "flying":
        status = "Pause"
    if info["outcome"] == "out_of_bounds" and tilt >= 60:
        status = "Hors zone : inclinaison > 60 deg"
    x, y = info.get("barge_xy_m", (0.0, 0.0))
    vx, vy = info.get("barge_velocity_m_s", (0.0, 0.0))
    gimbal = "-" if action is None else f"{action[1] * 10:+.1f} / {action[2] * 10:+.1f} deg"
    rows = [
        ("Scenario", mode),
        ("Etat", status),
        ("Temps simule", f"{info['time_s']:.2f} s"),
        ("Distance au centre", f"{info['distance_to_center_m']:.2f} m"),
        ("Hauteur", f"{obs[2] * 100:.1f} m"),
        ("Vitesse verticale", f"{obs[5] * 20:+.2f} m/s"),
        ("Vitesse horizontale", f"{np.linalg.norm(obs[3:5]) * 20:.2f} m/s"),
        ("Inclinaison", f"{tilt:.1f} deg"),
        ("Poussee", f"{thrust_n / MAX_THRUST_N:.0%}"),
        ("Tuyere X / Y", gimbal),
        ("Pont X / Y", f"{100 * x:+.0f} / {100 * y:+.0f} cm"),
        ("Vitesse pont X / Y", f"{vx:+.2f} / {vy:+.2f} m/s"),
    ]
    if "fuel_remaining_kg" in info:
        fuel = info["fuel_remaining_kg"]
        capacity = info.get("fuel_capacity_kg", 80)
        gauge = min(10, max(0, round(10 * fuel / capacity)))
        rows.append(("Carburant", f"[{'#' * gauge}{'-' * (10 - gauge)}] {fuel:.2f} / {capacity:g} kg"))
    if "deck_heave_m" in info:
        rows.append(("Houle", f"{info['deck_heave_m']:+.2f} m"))
    if "wind_xy_m_s" in info:
        wx, wy = info["wind_xy_m_s"]
        rows.append(("Vent X / Y", f"{wx:+.2f} / {wy:+.2f} m/s"))
    if "wind_velocity_m_s" in info:
        wx, wy = info["wind_velocity_m_s"][:2]
        rows.append(("Vent X / Y", f"{wx:+.2f} / {wy:+.2f} m/s"))
    if info["impact_vertical_m_s"] is not None:
        rows.append(("Premier contact", f"{info['impact_vertical_m_s']:+.2f} m/s"))
    if info.get("handover_time_s") is not None:
        rows.append(("Relais terminal", f"{info['handover_time_s']:.2f} s"))
    return rows


# Capture les images hors écran et garde les mesures finales dans un fichier lisible.
class FlightGif:
    def __init__(self, model, path):
        try:
            from PIL import Image, ImageDraw, ImageFont
        except ImportError as exc:
            raise RuntimeError(
                "Pillow est requis pour le GIF. Installe les dépendances verrouillées du dépôt."
            ) from exc
        self.image, self.draw = Image, ImageDraw
        self.title_font = ImageFont.load_default(size=17)
        self.label_font = ImageFont.load_default(size=12)
        self.value_font = ImageFont.load_default(size=13)
        self.path = path
        self.renderer = mujoco.Renderer(model, width=600, height=450)
        self.frames = []

    # Construit une image de vol et place les mesures dans un panneau latéral.
    def capture(self, env, camera, mode, obs, action, info, *, heading):
        force = engine_force(env)
        self.renderer.update_scene(env.data, camera=camera)
        draw_flame(self.renderer.scene, env, force)
        flight = self.image.fromarray(self.renderer.render())
        frame = self.image.new("RGB", (850, 450), "#14202b")
        frame.paste(flight, (0, 0))
        draw = self.draw.Draw(frame)
        draw.text((613, 10), heading, font=self.title_font, fill="#ffffff")
        draw.line((613, 34, 835, 34), fill="#385166")
        for index, (label, value) in enumerate(
            telemetry_rows(mode, obs, action, info, np.linalg.norm(force))
        ):
            y = 42 + index * 26
            draw.text((613, y), label, font=self.label_font, fill="#a6bbcc")
            draw.text((613, y + 12), value, font=self.value_font, fill="#ffffff")
        self.frames.append(frame.convert("P", palette=self.image.Palette.ADAPTIVE, colors=224))

    # Encode le GIF à 10 images/s et laisse l'issue lisible à la fin de chaque boucle.
    def save(self, summary):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.frames[0].save(
            self.path,
            save_all=True,
            append_images=self.frames[1:],
            duration=[100] * (len(self.frames) - 1) + [1500],
            loop=0,
        )
        self.path.with_suffix(".json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    # Libère le contexte OpenGL même si l'enregistrement échoue.
    def close(self):
        self.renderer.close()

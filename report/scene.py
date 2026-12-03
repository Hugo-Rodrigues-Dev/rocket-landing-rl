"""Les rendus de la scène du rapport (section 2), dans l'environnement MuJoCo d'entraînement.

    uv run python report/scene.py

Le modèle final de phase 2 vole en phase 3 (vagues), avec un seul allumage, sur les premiers vols du contrat :
- figures/scene-trajectoires.png : la trajectoire du bas de la fusée sur 12 vols, colorée selon l'issue ;
- figures/scene-freinage.png : un vol, vu de près pendant le freinage.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

from rocket_mathis.env import EnvConfig, RocketLandingEnv, decode
from rocket_mathis.evaluation.policies import load_policy, policy_config
from rocket_mathis.viz.capture import free_camera, render, trajectories

ICI = Path(__file__).resolve().parent
MODELE = ICI.parent / "players" / "mathis" / "models" / "ppo-final-phase2.zip"
GRAINES = range(10_000, 10_012)  # les premiers vols du contrat
LARGEUR, HAUTEUR = 1200, 1000  # deux images côte à côte


def environnement() -> tuple[RocketLandingEnv, object]:
    config = policy_config(str(MODELE), replace(EnvConfig(phase=3), single_burn=True))
    env = RocketLandingEnv(config=config)
    env.model.vis.global_.offwidth, env.model.vis.global_.offheight = LARGEUR, HAUTEUR
    return env, load_policy(str(MODELE), config)


def enregistrer(image: np.ndarray, nom: str) -> None:
    (ICI / "figures").mkdir(exist_ok=True)
    Image.fromarray(image).save(ICI / "figures" / f"{nom}.png", optimize=True)


def main() -> None:
    env, politique = environnement()

    traces = trajectories(env, politique, GRAINES)
    vue = free_camera(lookat=(0, 0, 58), distance=190, azimuth=135, elevation=-12)
    enregistrer(render(env.model, env.data, vue, LARGEUR, HAUTEUR, trails=traces), "scene-trajectoires")

    obs, _ = env.reset(seed=GRAINES[0])
    while decode(obs)["position"][2] > 12:  # altitude au-dessus du pont
        obs, *_ = env.step(politique(obs))
    fusee = env.data.body("fusee").xpos.copy()
    vue = free_camera(lookat=fusee - (0, 0, 8), distance=40, azimuth=140, elevation=-14)
    enregistrer(render(env.model, env.data, vue, LARGEUR, HAUTEUR), "scene-freinage")
    env.close()


if __name__ == "__main__":
    main()

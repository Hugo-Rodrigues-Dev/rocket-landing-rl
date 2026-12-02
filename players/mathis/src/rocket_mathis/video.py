"""Filmer des épisodes en GIF pour le journal.

    uv run python -m rocket_mathis.video runs/<run>/best_model.zip --difficulty 0 \\
        --seeds 0 1 2 --out docs/captures/etape-6/ppo.gif --title "PPO"

La caméra suit le milieu entre la fusée et la barge et recule quand elles s'éloignent,
pour que l'on voie toujours les deux. Un bandeau indique la version, le temps et l'altitude.
"""

import argparse
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import PPO, SAC, TD3

from rocket_mathis.config import EnvConfig, add_config_args, config_from_args
from rocket_mathis.env import RocketLandingEnv, action_size, decode, obs_size

OUTCOME_LABELS = {
    "landed": "POSÉE",
    "hard_landing": "ATTERRISSAGE DUR",
    "crash": "CRASH",
    "water": "À L'EAU",
    "out_of_bounds": "HORS ZONE",
    "timeout": "TEMPS ÉCOULÉ",
}


def _font(size: int):
    for name in ("Helvetica.ttc", "Arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _camera(env: RocketLandingEnv, cam: mujoco.MjvCamera, smooth: float = 0.2) -> None:
    rocket = env.data.site_xpos[env._base]
    barge = env._target()
    gap = np.linalg.norm(rocket - barge)
    target_lookat = (rocket + barge) / 2 + np.array([0, 0, 4.0])
    target_distance = max(35.0, 1.9 * gap + 15)  # fusée visible sous le bandeau
    # lissage pour éviter que la caméra tremble (smooth = 1 : cadrage immédiat)
    cam.lookat[:] = (1 - smooth) * cam.lookat + smooth * target_lookat
    k = 1.0 if smooth >= 1 else 0.75 * smooth  # le recul suit un peu plus lentement
    cam.distance = (1 - k) * cam.distance + k * target_distance


def record(env, policy, seeds, title: str, fps=10, speed=2.0, size=(400, 225)) -> tuple[list, list, list]:
    """Joue un épisode par graine et renvoie (images, durées en ms, issues). Accéléré ×speed."""
    frames, durations, outcomes = [], [], []
    every = max(1, round(speed / (fps * env.config.control_dt)))
    font, small = _font(14), _font(12)
    with mujoco.Renderer(env.model, size[1], size[0]) as renderer:
        for seed in seeds:
            obs, _ = env.reset(seed=seed)
            cam = mujoco.MjvCamera()
            cam.azimuth, cam.elevation = 135, -12
            _camera(env, cam, smooth=1.0)  # cadré dès la première image, même à 120 m
            done, step, info = False, 0, {"outcome": ""}
            while True:
                if step % every == 0 or done:
                    _camera(env, cam)
                    renderer.update_scene(env.data, camera=cam)
                    image = Image.fromarray(renderer.render())
                    draw = ImageDraw.Draw(image)
                    draw.rectangle((0, 0, size[0], 40), fill=(15, 20, 28))
                    draw.text((8, 3), title, fill=(255, 255, 255), font=font)
                    altitude = decode(obs)["position"][2]
                    status = f"t = {env.data.time:4.1f} s  h = {altitude:5.1f} m  ×{speed:g}"
                    draw.text((8, 22), status, fill=(200, 210, 220), font=small)
                    if done:
                        label = OUTCOME_LABELS.get(info["outcome"], info["outcome"])
                        color = (60, 200, 90) if info["outcome"] == "landed" else (230, 70, 60)
                        draw.rectangle((0, size[1] - 34, size[0], size[1]), fill=(15, 20, 28))
                        draw.text((8, size[1] - 28), label, fill=color, font=font)
                        frames.append(image)
                        durations.append(1500)  # arrêt sur l'issue
                        break
                    frames.append(image)
                    durations.append(int(1000 / fps))
                obs, _, terminated, truncated, info = env.step(policy(obs))
                done = terminated or truncated
                step += 1
            outcomes.append(info["outcome"])
    return frames, durations, outcomes


def save_gif(frames: list, durations: list, path: Path) -> Path:
    """Une seule palette de 64 couleurs, sans tramage : fichier bien plus léger."""
    path.parent.mkdir(parents=True, exist_ok=True)
    reference = frames[len(frames) // 2].quantize(colors=64, dither=Image.Dither.NONE)
    images = [f.quantize(palette=reference, dither=Image.Dither.NONE) for f in frames]
    images[0].save(path, save_all=True, append_images=images[1:], duration=durations, loop=0, optimize=True)
    return path


def load_policy(path: str, config: EnvConfig | None = None):
    """Politique déterministe d'un modèle SB3, vérifiée contre l'observation et les actions de `config`."""
    name = Path(path).as_posix().lower()
    algo = SAC if "sac" in name else TD3 if "td3" in name else PPO
    model = algo.load(path, device="cpu")
    got, expected = model.observation_space.shape[0], obs_size(config or EnvConfig())
    if got < expected and got in (26, 27):
        # modèle d'une phase précédente : l'observation d'une phase prolonge celle de la précédente
        # (26 → 27 avec le carburant → 32 avec le pont), il lit les `got` premières valeurs
        return lambda obs: model.predict(obs[..., :got], deterministic=True)[0]
    if got != expected:
        hint = {
            21: "modèle d'avant l'étape 6 (git checkout 189cc9e)",
            26: "modèle des phases 0 et 1 (--phase 0 ou 1)",
            27: "modèle de phase 2 (--phase 2)",
        }
        raise SystemExit(
            f"{path} attend {got} observations, l'environnement en donne {expected} : {hint.get(got, '?')}"
        )
    actions, expected = model.action_space.shape[0], action_size(config or EnvConfig())
    if actions != expected:
        hint = "modèle sans RCS (--set rcs_phase=4)" if actions == 3 else "modèle avec RCS"
        raise SystemExit(f"{path} commande {actions} actions, l'environnement en attend {expected} : {hint}")
    return lambda obs: model.predict(obs, deterministic=True)[0]


def make_policy(name: str, config: EnvConfig):
    """« pd » (impulsions), « burn » (un seul allumage), ou chemin d'un modèle SB3 (.zip)."""
    if name in ("pd", "burn"):
        from rocket_mathis.baseline_pd import PDController, SingleBurnController

        return (PDController if name == "pd" else SingleBurnController)(config)
    return load_policy(name, config)


def main():
    parser = argparse.ArgumentParser(description="Filmer un agent en GIF")
    parser.add_argument("model", help="chemin du .zip SB3, « pd » ou « burn »")
    add_config_args(parser)
    parser.add_argument("--difficulty", type=float, default=1.0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--title", default="")
    parser.add_argument("--speed", type=float, default=2.0, help="accélération de la vidéo")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    env = RocketLandingEnv(config_from_args(args))
    env.set_difficulty(args.difficulty)
    policy = make_policy(args.model, env.config)
    frames, durations, outcomes = record(env, policy, args.seeds, args.title, speed=args.speed)
    path = save_gif(frames, durations, Path(args.out))
    print(f"{path} : {len(frames)} images, {path.stat().st_size / 1e6:.1f} Mo, issues {outcomes}")


if __name__ == "__main__":
    main()

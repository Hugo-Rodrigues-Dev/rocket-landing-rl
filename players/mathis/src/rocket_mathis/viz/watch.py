"""Regarder un agent voler en direct, dans le visualiseur interactif de MuJoCo.

    uv run mjpython -m rocket_mathis.viz.watch players/mathis/models/ppo-grouped-phase2.zip --phase 2
    uv run mjpython -m rocket_mathis.viz.watch burn --phase 2 --set fuel.mass=50   # PD à un seul allumage

Sur macOS, le visualiseur interactif demande `mjpython` (installé avec MuJoCo) ; ailleurs, `python`.
Les épisodes s'enchaînent sur les graines du contrat (10 000…), en temps réel (`--speed` pour
accélérer). La caméra suit la fusée et la barge ; la souris la reprend (clic droit pour tourner,
molette pour zoomer). L'issue de chaque vol s'affiche dans le terminal. Fermer la fenêtre arrête.
"""

import argparse
import time

import mujoco
import mujoco.viewer

from rocket_mathis.env import RocketLandingEnv, decode
from rocket_mathis.env.config import add_config_args, config_from_args
from rocket_mathis.evaluation.evaluate import EVAL_SEEDS
from rocket_mathis.evaluation.policies import make_policy, policy_config
from rocket_mathis.viz.video import OUTCOME_LABELS, follow_camera


def main():
    parser = argparse.ArgumentParser(description="Regarder un agent en direct")
    parser.add_argument("policy", help="chemin du .zip SB3, « pd » ou « burn »")
    add_config_args(parser)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(EVAL_SEEDS))
    parser.add_argument("--difficulty", type=float, default=1.0)
    parser.add_argument("--speed", type=float, default=1.0, help="1 = temps réel")
    parser.add_argument("--free-camera", action="store_true", help="ne pas suivre la fusée")
    args = parser.parse_args()

    env = RocketLandingEnv(policy_config(args.policy, config_from_args(args)))
    env.set_difficulty(args.difficulty)
    policy = make_policy(args.policy, env.config)
    period = env.config.control_dt / args.speed
    landed = 0

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.azimuth, viewer.cam.elevation = 135, -12
        for n, seed in enumerate(args.seeds, start=1):
            obs, _ = env.reset(seed=seed)
            if not args.free_camera:
                follow_camera(env, viewer.cam, smooth=1.0)
            done, info = False, {}
            while not done and viewer.is_running():
                start = time.perf_counter()
                obs, _, terminated, truncated, info = env.step(policy(obs))
                done = terminated or truncated
                if not args.free_camera:
                    follow_camera(env, viewer.cam)
                if hasattr(viewer, "set_texts"):  # bandeau dans la fenêtre (MuJoCo ≥ 3.3)
                    o = decode(obs)
                    status = f"t = {env.data.time:4.1f} s   h = {o['position'][2]:5.1f} m"
                    if "fuel" in o:
                        status += f"   carburant {o['fuel'][0] * env.config.fuel.mass:4.1f} kg"
                    viewer.set_texts((None, mujoco.mjtGridPos.mjGRID_TOPLEFT, f"graine {seed}", status))
                viewer.sync()
                time.sleep(max(0.0, period - (time.perf_counter() - start)))
            if not viewer.is_running():
                break
            landed += info["outcome"] == "landed"
            extra = ""
            if "fuel_remaining" in info:
                extra = f", {info['ignitions']} allumage(s), {info['fuel_remaining']:.1f} kg restants"
            label = OUTCOME_LABELS.get(info["outcome"], info["outcome"])
            print(f"graine {seed} : {label}{extra}   ({landed}/{n} posées)", flush=True)
            time.sleep(1.0)  # arrêt sur l'issue


if __name__ == "__main__":
    main()

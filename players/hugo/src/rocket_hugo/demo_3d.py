"""Rejoue et compare les pilotes de Hugo dans le visualiseur 3D."""

import argparse
import json
from contextlib import ExitStack, nullcontext
from math import acos, atan2, degrees
from pathlib import Path
from queue import Empty, SimpleQueue
from time import perf_counter, sleep

import mujoco
import numpy as np

from rocket_hugo.demo_vertical import braking_action
from rocket_hugo.env import GIMBAL_LIMIT_RAD
from rocket_hugo.landing_experiment import CONTROL_MODES, apply_residual
from rocket_hugo.phase0_pilot import pilot_action
from rocket_hugo.phases import PHASES
from rocket_hugo.vertical import CONTROL_DT_S, MAX_THRUST_N, VerticalState, thrust_newtons

MODES = ("freefall", "weight", "brake", "tilt-open", "tilt-stabilize", "gimbal", "random", "pilot", "learned")
COMPARISON_MODES = ("pilot", "ppo", "sac")
COMPARISON_LABELS = {"pilot": "Pilote seul", "ppo": "Pilote + PPO", "sac": "Pilote + SAC"}
COMPARISON_CONTROLS = (
    "1 = Pilote seul | 2 = Pilote + PPO | 3 = Pilote + SAC\n"
    "D Changer le depart | V / B Moins / plus de decisions apprises\n"
    "P Lecture / pause | N Un pas | R Rejouer | F Changer de phase (0 / 1)",
    "",
)
COMPARISON_SEEDS = (10046, 7200)
FINAL_TRAINING_STEPS = 8192
MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
FIXED_ACTIONS = {"freefall": (-1, 0, 0), "weight": (0, 0, 0), "gimbal": (0.3, 0.65, 0)}
OUTCOMES = {
    "flying": "En vol",
    "landed": "Posee",
    "hard_landing": "Impact dur",
    "crash": "Corps touche",
    "water": "A l'eau",
    "out_of_bounds": "Hors zone",
    "timeout": "Temps ecoule",
}


# Ajuste le cadrage pour garder la fusée et la barge visibles durant la descente.
def _frame_descent(camera, observation, info=None):
    # Les trois premières observations sont des distances divisées par 100 m.
    # Viser à mi-chemin du pont et de la fusée laisse les deux dans le champ.
    height_m = max(0.0, float(observation[2]) * 100)
    deck_x, deck_y = (info or {}).get("barge_xy_m", (0, 0))
    camera.lookat[:] = (
        deck_x + float(observation[0]) * 50,
        deck_y + float(observation[1]) * 50,
        0.5 * height_m + 6,
    )
    camera.distance = 25 + 1.35 * height_m


# Choisit la commande du scénario, fixe, aléatoire ou calculée par une règle manuelle.
def _action(mode, observation, rng, policy=None, control="residual"):
    if mode in FIXED_ACTIONS:
        return FIXED_ACTIONS[mode]
    if mode == "random":
        return rng.uniform(-1, 1, size=3)
    if mode == "pilot":
        return pilot_action(observation)
    if mode in ("learned", "ppo", "sac"):
        command = policy(observation)
        return apply_residual(observation, command)[0] if control == "residual" else command

    # La règle de freinage attend des mètres et des m/s, comme dans la démo verticale.
    height, speed = float(observation[2]) * 100, float(observation[5]) * 20
    thrust = braking_action(VerticalState(height, speed))
    gimbal_x = 0.0
    if mode == "tilt-stabilize":
        # Les composantes y et z de l'axe de la fusée donnent son angle dans le plan yz.
        angle_x = atan2(-observation[10], observation[11])
        rate_x = float(observation[12]) * 2
        # Une tuyère positive produit un couple autour de -x. Le terme de vitesse
        # amortit le redressement, et la division convertit l'angle en commande normalisée.
        gimbal_x = float(np.clip((1.2 * angle_x + 0.8 * rate_x) / GIMBAL_LIMIT_RAD, -1, 1))
    return thrust, gimbal_x, 0.0


# Convertit les observations normalisées en unités lisibles et rafraîchit le visualiseur.
def _draw_hud(window, mode, obs, action, info, paused, controls=None, comparison=None):
    status = OUTCOMES[info["outcome"]]
    if paused and info["outcome"] == "flying":
        status = "Pause"
    # obs[11] est le cosinus de l'inclinaison. Le bornage protège arccos des arrondis.
    tilt = degrees(acos(float(np.clip(obs[11], -1, 1))))
    thrust = 0.0 if action is None else thrust_newtons(action[0]) / MAX_THRUST_N * 100
    gimbal = "-" if action is None else f"{action[1] * 10:+.1f} / {action[2] * 10:+.1f} deg"
    telemetry = [
        ("Scenario", mode),
        ("Etat", status),
        ("Temps simule", f"{info['time_s']:.2f} s"),
        ("Hauteur", f"{obs[2] * 100:.1f} m"),
        ("Vitesse verticale", f"{obs[5] * 20:+.2f} m/s"),
        ("Inclinaison", f"{tilt:.1f} deg"),
        ("Poussee", f"{thrust:.0f} %"),
        ("Tuyere X / Y", gimbal),
    ]
    if info["impact_vertical_m_s"] is not None:
        telemetry.append(("Premier contact", f"{info['impact_vertical_m_s']:+.2f} m/s"))
    if comparison is not None:
        telemetry.extend(
            (
                ("Distance au centre", f"{info['distance_to_center_m']:.2f} m"),
                ("Vitesse horizontale", f"{np.linalg.norm(obs[3:5]) * 20:.2f} m/s"),
            )
        )
    if "barge_xy_m" in info:
        x, y = info["barge_xy_m"]
        vx, vy = info["barge_velocity_m_s"]
        telemetry.append(("Derive X / Y", f"{x:+.2f} / {y:+.2f} m"))
        telemetry.append(("Vitesse du pont", f"{vx:+.2f} / {vy:+.2f} m/s"))
    if controls is None:
        controls = (
            "1 Chute | 2 Poids | 3 Freinage | 4 Angle libre | 5 Redressement",
            "R Rejouer | P Pause | N Un pas",
        )
    overlays = [
        (
            mujoco.mjtFontScale.mjFONTSCALE_100,
            mujoco.mjtGridPos.mjGRID_TOPLEFT,
            "\n".join(label for label, _ in telemetry),
            "\n".join(value for _, value in telemetry),
        ),
        (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, *controls),
    ]
    if comparison is not None:
        phase, seed, results, stage, stages = comparison
        # Le repère se déplace entre les versions effectivement disponibles sur disque.
        indicator = "-".join("[o]" if step == stage else " o " for step in stages)
        # Conserve les résultats terminés lorsque l'utilisateur change de pilote ou rejoue un vol.
        overlays.append(
            (
                mujoco.mjtFontScale.mjFONTSCALE_100,
                mujoco.mjtGridPos.mjGRID_TOPRIGHT,
                "\n".join((f"Phase {phase}", "Depart", "Apprentissage PPO/SAC", *COMPARISON_LABELS.values())),
                "\n".join(
                    (
                        PHASES[phase].label,
                        f"{seed}",
                        f"{stage} decisions {indicator}" if stage is not None else "Modeles indisponibles",
                        *(_result_line(results.get(m)) for m in COMPARISON_MODES),
                    )
                ),
            )
        )
    window.set_texts(overlays)
    window.sync()


# Résume un vol avec des unités communes, y compris lorsque la fusée ne touche jamais le pont.
def _result_line(info):
    if info is None:
        return "A comparer"
    impact = info["impact_vertical_m_s"]
    contact = "--" if impact is None else f"{impact:+.2f} m/s"
    return f"{OUTCOMES[info['outcome']]} | {info['distance_to_center_m']:.2f} m | {contact}"


# Charge un modèle sauvegardé et expose seulement sa commande déterministe.
def _load_policy(algo, path):
    import torch

    from rocket_hugo.algorithms import ALGORITHMS

    torch.set_num_threads(1)
    model = ALGORITHMS[algo].load(path, device="cpu")

    # Utilise la même prédiction que l'évaluation officielle.
    def predict(observation):
        return model.predict(observation, deterministic=True)[0]

    return predict


# Recense les versions locales communes aux deux algorithmes et ajoute les modèles évalués.
def _comparison_models(phase=0):
    learned_modes = COMPARISON_MODES[1:]
    runs_dir = MODELS_DIR.parent / "runs"
    paths = {
        algo: {
            int(path.stem.removeprefix("step-")): path
            for path in (runs_dir / f"phase{phase}-history-{algo}").glob("step-*.zip")
            if path.stem.removeprefix("step-").isdigit()
        }
        for algo in learned_modes
    }
    for algo in learned_modes:
        final = MODELS_DIR / f"phase{phase}-{algo}-residual.zip"
        if final.is_file():
            paths[algo][FINAL_TRAINING_STEPS] = final
        elif phase != 0:
            # Permet de rejouer un candidat local sans le présenter comme un modèle validé.
            report = runs_dir / f"phase{phase}-{algo}-official.json"
            if report.is_file():
                selected = json.loads(report.read_text(encoding="utf-8")).get("selection")
                if selected:
                    local = MODELS_DIR.parents[2] / selected["model"]
                    if local.is_file():
                        paths[algo][selected["decisions"]] = local
    return paths, sorted(set.intersection(*(set(paths[algo]) for algo in learned_modes)))


# Ouvre le panneau à la souris si Tk est disponible sur la machine.
def _open_replay_controls(phase, stages, stage, seed, publish):
    try:
        from tkinter import TclError

        from rocket_hugo.replay_controls import ReplayControls
    except ImportError:
        print("Tk indisponible : V/B permettent de choisir les décisions apprises.")
        return None
    try:
        return ReplayControls(phase, stages, stage, seed, publish)
    except TclError as error:
        print(f"Curseur indisponible ({error}). Utilise V/B dans MuJoCo.")
        return None


# Prépare le type de départ et la source aléatoire associés au scénario.
def _reset(env, mode, seed):
    start = "vertical"
    if mode.startswith("tilt-"):
        start = "tilted"
    elif mode in ("random", "pilot", "learned", "ppo", "sac"):
        start = "contract"
    obs, info = env.reset(seed=seed, options={"start": start})
    return obs, info, np.random.default_rng(seed)


# Traite les raccourcis, avance la simulation et rapporte l'issue du scénario.
#
# En mode sans fenêtre, termine après un vol. Avec la fenêtre, conserve
# l'image finale pour permettre de changer de scénario ou de recommencer.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=(*MODES, "compare"), default="brake")
    parser.add_argument("--phase", type=int, choices=PHASES, default=0)
    parser.add_argument("--seed", type=int, help="Graine du départ ; la comparaison a des départs par phase.")
    parser.add_argument(
        "--checkpoint", type=int, help="Nombre de décisions apprises à rejouer en comparaison."
    )
    parser.add_argument("--headless", action="store_true", help="Calcule le vol sans ouvrir de fenêtre.")
    parser.add_argument(
        "--keyboard-only", action="store_true", help="Ouvre MuJoCo sans le panneau du curseur."
    )
    parser.add_argument("--algo", choices=("ppo", "sac"))
    parser.add_argument("--model", type=Path)
    parser.add_argument("--control", choices=CONTROL_MODES, default="residual")
    args = parser.parse_args()
    while True:
        next_phase = _run_phase(parser, args)
        if next_phase is None:
            return
        # Chaque phase recharge sa scène et ses politiques sans toucher aux fichiers de l'autre.
        args.phase, args.checkpoint = next_phase, None


# Ouvre le visualiseur d'une phase ; renvoie le numéro de la suivante si F est pressée.
def _run_phase(parser, args):
    compare = args.mode == "compare"
    phase = PHASES[args.phase]
    presets = COMPARISON_SEEDS if args.phase == 0 else tuple(phase.development_seeds)[:2]
    seed = args.seed if args.seed is not None else (presets[0] if compare else 12)
    policies = {}
    results = {}
    if not compare and args.checkpoint is not None:
        parser.error("--checkpoint s'utilise avec --mode compare.")
    if compare:
        if args.algo or args.model or args.control != "residual":
            parser.error(
                "La comparaison utilise les modèles résiduels enregistrés pour la phase sélectionnée."
            )
        paths, stages = _comparison_models(args.phase)
        stage = args.checkpoint if args.checkpoint is not None else (stages[-1] if stages else None)
        if stage is not None and stage not in stages:
            parser.error(f"Version introuvable. Décisions disponibles : {', '.join(map(str, stages))}.")
    if args.mode == "learned":
        if args.model is None or args.algo is None:
            parser.error("--mode learned nécessite --algo et --model.")
        policies["learned"] = _load_policy(args.algo, args.model)

    env, mode, keys = phase.environment(), ("pilot" if compare else args.mode), SimpleQueue()
    obs, info, rng = _reset(env, mode, seed)
    paused, done = compare and not args.headless, False
    action = None
    total_reward = 0.0

    viewer_context = nullcontext(None)
    if not args.headless:
        from mujoco import viewer

        viewer_context = viewer.launch_passive(
            env.model, env.data, key_callback=keys.put, show_left_ui=False, show_right_ui=False
        )

    with viewer_context as window, ExitStack() as cleanup:
        panel = None
        if window:
            window.cam.azimuth, window.cam.elevation = 125, -22
            _frame_descent(window.cam, obs, info)
            if compare:
                if not args.keyboard_only:
                    panel = _open_replay_controls(args.phase, stages, stage, seed, keys.put)
                    if panel is not None:
                        cleanup.callback(panel.close)
                print(f"Phase {args.phase} · {phase.label} · Départ {seed}\n{COMPARISON_CONTROLS[0]}")
                if len(stages) == 1:
                    print(
                        "Seule la version finale est disponible ici. Voir le README pour recréer les autres."
                    )
            else:
                print("1 chute, 2 poids, 3 freinage, 4 angle libre, 5 redressement.")
                print("R rejoue, P pause, N avance.")
        shortcuts = (COMPARISON_MODES if stages else ("pilot",)) if compare else MODES[:5]
        while window is None or window.is_running():
            frame_start = perf_counter()
            single_step = False
            if panel is not None:
                panel.sync(stage, seed)
            # Le clavier et le curseur postent dans une file. Seule cette boucle modifie le vol.
            while True:
                try:
                    key = keys.get_nowait()
                except Empty:
                    break
                requested_stage = None
                if isinstance(key, tuple):
                    _, requested_stage = key
                    key = 0  # La sélection à la souris rejoint le traitement des touches V/B.
                if compare and key == ord("F"):
                    return (args.phase + 1) % len(PHASES)
                if key == ord("P"):
                    paused = not paused
                elif key == ord("N"):
                    paused = single_step = True
                elif (
                    key == ord("R")
                    or 0 <= key - ord("1") < len(shortcuts)
                    or (compare and (requested_stage is not None or key in (ord("D"), ord("V"), ord("B"))))
                ):
                    if compare and key == ord("D"):
                        seed = presets[1] if seed == presets[0] else presets[0]
                        results.clear()
                        paused, single_step = True, False
                    elif compare and (requested_stage is not None or key in (ord("V"), ord("B"))):
                        if not stages:
                            continue
                        if requested_stage is None:
                            offset = -1 if key == ord("V") else 1
                            index = min(len(stages) - 1, max(0, stages.index(stage) + offset))
                            requested_stage = stages[index]
                        if requested_stage not in stages or requested_stage == stage:
                            continue
                        stage = requested_stage
                        # Le pilote seul ne dépend pas du nombre de décisions apprises.
                        results.pop("ppo", None)
                        results.pop("sac", None)
                        paused, single_step = True, False
                    elif key != ord("R"):
                        mode = shortcuts[key - ord("1")]
                    obs, info, rng = _reset(env, mode, seed)
                    done, action, total_reward = False, None, 0.0
                    if window:
                        _frame_descent(window.cam, obs, info)

            if not done and (not paused or single_step):
                policy = policies.get(mode)
                if compare and mode in paths:
                    key = (mode, stage)
                    if key not in policies:
                        policies[key] = _load_policy(mode, paths[mode][stage])
                    policy = policies[key]
                action = _action(mode, obs, rng, policy, args.control)
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                done = terminated or truncated
                if window:
                    _frame_descent(window.cam, obs, info)
                if done:
                    if compare:
                        results[mode] = info
                        label = COMPARISON_LABELS[mode]
                        if mode != "pilot":
                            label += f" ({stage} décisions)"
                        print(f"{label} : {_result_line(info)}")
                    else:
                        print(
                            f"{mode}: {info['outcome']}, t={info['time_s']:.2f} s, retour={total_reward:+.0f}"
                        )
                        if info["impact_vertical_m_s"] is not None:
                            print(f"Premier contact : {info['impact_vertical_m_s']:+.2f} m/s")
                    if window is None:
                        if not compare or len(results) == len(shortcuts):
                            break
                        mode = shortcuts[len(results)]
                        obs, info, rng = _reset(env, mode, seed)
                        done = False
            if window:
                _draw_hud(
                    window,
                    COMPARISON_LABELS[mode] if compare else mode,
                    obs,
                    action,
                    info,
                    paused,
                    controls=COMPARISON_CONTROLS if compare else None,
                    comparison=(args.phase, seed, results, stage, stages) if compare else None,
                )
                # Cadence le rendu en temps réel et retire le temps passé à calculer l'image.
                sleep(max(0, CONTROL_DT_S - (perf_counter() - frame_start)))


if __name__ == "__main__":
    main()

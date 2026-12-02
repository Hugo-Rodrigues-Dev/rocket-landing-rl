"""Rejoue et compare les pilotes de Hugo dans le visualiseur 3D."""

import argparse
import json
from contextlib import ExitStack, nullcontext
from math import atan2, hypot
from pathlib import Path
from queue import Empty, SimpleQueue
from time import perf_counter, sleep

import mujoco
import numpy as np

from rocket_hugo.demos.demo_vertical import braking_action
from rocket_hugo.demos.replay_visuals import OUTCOMES, FlightGif, draw_flame, engine_force, telemetry_rows
from rocket_hugo.pilot.phase0_pilot import pilot_action
from rocket_hugo.simulation.env import GIMBAL_LIMIT_RAD
from rocket_hugo.simulation.phase2_env import FuelBargeEnv
from rocket_hugo.simulation.phases import PHASES
from rocket_hugo.simulation.vertical import CONTROL_DT_S, VerticalState
from rocket_hugo.training.direct_curriculum import (
    APPROACH_LEVELS,
    BRAKING_LEVELS,
    LEVELS,
    REFERENCE_LEVELS,
    direct_command,
    direct_observation,
    interpolate_start,
    uses_deck_velocity,
)
from rocket_hugo.training.landing_experiment import CONTROL_MODES, apply_residual

MODES = ("freefall", "weight", "brake", "tilt-open", "tilt-stabilize", "gimbal", "random", "pilot", "learned")
COMPARISON_MODES = ("pilot", "ppo", "sac")
DIRECT_MODES = {"ppo-direct": "ppo", "sac-direct": "sac"}
COMPARISON_LABELS = {
    "pilot": "Pilote seul",
    "ppo": "Pilote + PPO",
    "sac": "Pilote + SAC",
    "ppo-direct": "PPO sans pilote",
    "sac-direct": "SAC sans pilote",
}
COMPARISON_SEEDS = (10046, 7200)
FINAL_TRAINING_STEPS = 8192
MODELS_DIR = Path(__file__).resolve().parents[3] / "models"
FIXED_ACTIONS = {"freefall": (-1, 0, 0), "weight": (0, 0, 0), "gimbal": (0.3, 0.65, 0)}


# Ajuste le cadrage pour garder la fusée et la barge visibles durant la descente.
def _frame_descent(camera, observation, info=None):
    # Cadre à la fois le pont et le corps entier, même après une forte dérive latérale.
    x, y, height = (float(value) * 100 for value in observation[:3])
    rocket_top = max(0.0, height) + 11
    deck_x, deck_y = (info or {}).get("barge_xy_m", (0, 0))
    camera.lookat[:] = (deck_x + x / 2, deck_y + y / 2, 1 + rocket_top / 2)
    camera.distance = 25 + 1.65 * hypot(x, y, rocket_top)


# Le changement de départ retrouve une vue d'ensemble, même après rotation manuelle.
def _reset_camera(camera, observation, info):
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.azimuth, camera.elevation = 125, -38
    _frame_descent(camera, observation, info)


# Choisit la commande du scénario, fixe, aléatoire ou calculée par une règle manuelle.
def _action(mode, observation, rng, policy=None, control="residual"):
    if mode in FIXED_ACTIONS:
        return FIXED_ACTIONS[mode]
    if mode == "random":
        return rng.uniform(-1, 1, size=3)
    if mode == "pilot":
        return pilot_action(observation)
    if mode in ("learned", "ppo", "sac", *DIRECT_MODES):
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
def _draw_hud(window, mode, obs, action, info, paused, thrust_n, controls=None, comparison=None):
    telemetry = telemetry_rows(mode, obs, action, info, thrust_n, paused=paused)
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
        phase, seed, results, stage, stages, direct_paths, start_label = comparison
        # Le repère se déplace entre les versions effectivement disponibles sur disque.
        indicator = "-".join("[o]" if step == stage else " o " for step in stages)
        # Conserve les résultats terminés lorsque l'utilisateur change de pilote ou rejoue un vol.
        rows = tuple(COMPARISON_LABELS)
        overlays.append(
            (
                mujoco.mjtFontScale.mjFONTSCALE_100,
                mujoco.mjtGridPos.mjGRID_TOPRIGHT,
                "\n".join(
                    (
                        f"Phase {phase}",
                        "Depart",
                        "Apprentissage avec pilote",
                        *(COMPARISON_LABELS[m] for m in rows),
                    )
                ),
                "\n".join(
                    (
                        start_label,
                        f"{seed}",
                        f"{stage} decisions {indicator}" if stage is not None else "Modeles indisponibles",
                        *(
                            f"Modele phase {phase} indisponible"
                            if m in DIRECT_MODES and m not in direct_paths
                            else _result_line(results.get(m))
                            for m in rows
                        ),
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
def _load_policy(algo, path, *, direct_phase=None):
    import torch

    from rocket_hugo.training.train_direct import get_algorithm

    torch.set_num_threads(1)
    model = get_algorithm(algo).load(path, device="cpu")

    # Utilise la même prédiction que l'évaluation officielle.
    def predict(observation):
        if direct_phase is None:
            return model.predict(observation, deterministic=True)[0]
        observe = uses_deck_velocity(model.observation_space.shape, direct_phase)
        features = direct_observation(observation, observe_deck_velocity=observe)
        return direct_command(model.predict(features, deterministic=True)[0])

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
def _open_replay_controls(phase, stages, stage, seed, publish, direct_paths):
    try:
        from tkinter import TclError

        from rocket_hugo.demos.replay_controls import ReplayControls
    except ImportError:
        print("Tk indisponible : V/B permettent de choisir les décisions apprises.")
        return None
    try:
        return ReplayControls(phase, stages, stage, seed, publish, direct_paths)
    except TclError as error:
        print(f"Curseur indisponible ({error}). Utilise V/B dans MuJoCo.")
        return None


# Prépare le type de départ et la source aléatoire associés au scénario.
def _reset(env, mode, seed):
    start = "vertical"
    if mode.startswith("tilt-"):
        start = "tilted"
    elif mode in ("random", "learned", *COMPARISON_LABELS):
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
    parser.add_argument("--legacy-phase2", action="store_true", help="Rejoue la scène historique à 80 kg.")
    parser.add_argument("--seed", type=int, help="Graine du départ ; la comparaison a des départs par phase.")
    parser.add_argument(
        "--checkpoint", type=int, help="Nombre de décisions apprises à rejouer en comparaison."
    )
    parser.add_argument("--headless", action="store_true", help="Calcule le vol sans ouvrir de fenêtre.")
    parser.add_argument("--gif", type=Path, help="Exporte un vol et son résumé JSON sans ouvrir MuJoCo.")
    parser.add_argument(
        "--keyboard-only", action="store_true", help="Ouvre MuJoCo sans le panneau du curseur."
    )
    parser.add_argument("--algo", choices=("ppo", "sac", "td3", "tqc", "trpo"))
    parser.add_argument("--model", type=Path)
    parser.add_argument(
        "--relay-model", type=Path, help="PPO spécialiste associé au modèle d'approche de phase 1."
    )
    parser.add_argument("--control", choices=CONTROL_MODES, default="residual")
    parser.add_argument(
        "--direct-level", type=int, choices=range(len(LEVELS)), help="Palier du rejeu direct."
    )
    parser.add_argument(
        "--direct-bridge", action="store_true", help="Rejoue le départ intermédiaire du palier direct."
    )
    curriculum = parser.add_mutually_exclusive_group()
    curriculum.add_argument(
        "--approach-level",
        type=int,
        choices=range(len(APPROACH_LEVELS)),
        help="Rejoue le palier du curriculum de recentrage dans le comparateur de phase 0.",
    )
    curriculum.add_argument(
        "--braking-level",
        type=int,
        choices=range(len(BRAKING_LEVELS)),
        help="Rejoue le palier du curriculum de freinage dans le comparateur de phase 0.",
    )
    curriculum.add_argument(
        "--reference-level",
        type=int,
        choices=range(len(REFERENCE_LEVELS)),
        help="Rejoue le palier du curriculum inspiré de Mathis dans le comparateur de phase 0.",
    )
    for algo in DIRECT_MODES.values():
        parser.add_argument(
            f"--direct-{algo}", type=Path, help=f"Sauvegarde directe {algo.upper()} à rejouer en comparaison."
        )
    args = parser.parse_args()
    if args.relay_model and (
        args.mode != "learned" or args.phase != 1 or args.algo != "ppo" or args.control != "direct"
    ):
        parser.error("--relay-model exige --mode learned --phase 1 --algo ppo --control direct.")
    if args.gif:
        if args.mode == "compare" or args.gif.suffix.lower() != ".gif":
            parser.error("--gif exige un scénario individuel et un fichier .gif.")
        args.headless = True
    args.direct_model_phase = args.phase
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
    relay = None
    if args.direct_level is not None and (args.mode != "learned" or args.control != "direct"):
        parser.error("--direct-level exige --mode learned --control direct.")
    if args.direct_bridge and not args.direct_level:
        parser.error("--direct-bridge exige un --direct-level supérieur à 0.")
    if not compare and args.checkpoint is not None:
        parser.error("--checkpoint s'utilise avec --mode compare.")
    if not compare and any(
        level is not None for level in (args.approach_level, args.braking_level, args.reference_level)
    ):
        parser.error("Les paliers de comparaison s'utilisent avec --mode compare.")
    approach_level = args.approach_level if args.phase == 0 else None
    braking_level = args.braking_level if args.phase == 0 else None
    reference_level = args.reference_level if args.phase == 0 else None
    direct_overrides = {
        mode: getattr(args, f"direct_{algo}") if args.phase == args.direct_model_phase else None
        for mode, algo in DIRECT_MODES.items()
    }
    if not compare and any(direct_overrides.values()):
        parser.error("--direct-ppo et --direct-sac s'utilisent avec --mode compare.")
    if compare:
        if args.algo or args.model or args.control != "residual":
            parser.error("La comparaison sélectionne les modèles enregistrés pour la phase demandée.")
        paths, stages = _comparison_models(args.phase)
        stage = args.checkpoint if args.checkpoint is not None else (stages[-1] if stages else None)
        if stage is not None and stage not in stages:
            parser.error(f"Version introuvable. Décisions disponibles : {', '.join(map(str, stages))}.")
        # Les fichiers directs donnés en ligne de commande appartiennent à la phase de lancement.
        direct_paths = {}
        for mode, algo in DIRECT_MODES.items():
            override = direct_overrides[mode]
            published = MODELS_DIR / f"phase{args.phase}-{algo}-direct.zip"
            if override is not None:
                path = override
            elif published.is_file():
                path = published
            elif args.phase == 0:
                path = MODELS_DIR.parent / "runs" / f"direct-full-{algo}" / "final.zip"
            else:
                continue
            if path.is_file():
                direct_paths[mode] = path
            elif override:
                parser.error(f"Sauvegarde directe introuvable : {override}")
        shortcuts = {
            ord(str(index)): mode
            for index, mode in enumerate(COMPARISON_LABELS, start=1)
            if mode == "pilot" or (stages and mode in paths) or mode in direct_paths
        }
        control_lines = [
            " | ".join(
                f"{chr(key)} {COMPARISON_LABELS[mode]}"
                for key, mode in shortcuts.items()
                if mode not in DIRECT_MODES
            ),
            "D Changer le depart | V / B Apprentissage avec pilote",
            "P Lecture / pause | N Un pas | R Rejouer | F Changer de phase (0 a 4)",
        ]
        if direct_paths:
            control_lines.insert(
                1,
                " | ".join(
                    f"{chr(key)} {COMPARISON_LABELS[mode]}"
                    for key, mode in shortcuts.items()
                    if mode in direct_paths
                ),
            )
        comparison_controls = ("\n".join(control_lines), "")
    else:
        shortcuts = {ord(str(index)): mode for index, mode in enumerate(MODES[:5], start=1)}
    if args.mode == "learned":
        if args.model is None or args.algo is None:
            parser.error("--mode learned nécessite --algo et --model.")
        if args.phase >= 3 and (args.control != "direct" or args.direct_level is None):
            parser.error("En phase 3 ou 4, utilise --control direct --direct-level 7 pour rejouer un PPO.")
        if args.algo in ("td3", "tqc", "trpo") and args.direct_level is None:
            parser.error("Ce modèle exige --control direct et --direct-level.")
        if args.relay_model:
            from rocket_hugo.ppo.terminal_ppo import load_relay

            relay = load_relay(args.model, args.relay_model)
        else:
            direct_phase = args.phase if args.direct_level is not None else None
            policies["learned"] = _load_policy(args.algo, args.model, direct_phase=direct_phase)

    environment = FuelBargeEnv if args.phase == 2 and args.legacy_phase2 else phase.environment
    env, mode, keys = environment(), ("pilot" if compare else args.mode), SimpleQueue()
    start_label = phase.label
    if approach_level is not None:
        env.start_ranges = APPROACH_LEVELS[approach_level]
        start_label = f"Approche palier {approach_level}"
    if braking_level is not None:
        env.start_ranges = BRAKING_LEVELS[braking_level]
        start_label = f"Freinage palier {braking_level}"
    if reference_level is not None:
        env.start_ranges = REFERENCE_LEVELS[reference_level]
        start_label = f"Reference palier {reference_level}"
    if args.direct_level is not None:
        env.start_ranges = interpolate_start(args.direct_level, 0.5 if args.direct_bridge else 1.0)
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
        capture = None
        if args.gif:
            capture = FlightGif(env.model, args.gif)
            cleanup.callback(capture.close)
            camera = mujoco.MjvCamera()
            _reset_camera(camera, obs, info)
            heading = f"Phase {args.phase} | Depart {seed}"
            recording_mode = (
                "PPO avec relais" if relay else f"{args.algo.upper()} ({args.control})" if args.algo else mode
            )
            capture.capture(env, camera, recording_mode, obs, action, info, heading=heading)
            frame_step = 0
        if window:
            _reset_camera(window.cam, obs, info)
            if compare:
                if not args.keyboard_only:
                    panel = _open_replay_controls(args.phase, stages, stage, seed, keys.put, direct_paths)
                    if panel is not None:
                        cleanup.callback(panel.close)
                print(f"Phase {args.phase} · {phase.label} · Départ {seed}\n{comparison_controls[0]}")
                if len(stages) == 1:
                    print(
                        "Seule la version finale est disponible ici. Voir le README pour recréer les autres."
                    )
            else:
                print("1 chute, 2 poids, 3 freinage, 4 angle libre, 5 redressement.")
                print("R rejoue, P pause, N avance.")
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
                    or key in shortcuts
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
                        if mode in direct_paths:
                            continue  # Le réseau direct utilise sa propre sauvegarde.
                        paused, single_step = True, False
                    elif key != ord("R"):
                        mode = shortcuts[key]
                        if compare:
                            paused, single_step = True, False
                    elif mode in DIRECT_MODES:
                        # Reprend le dernier fichier publié lorsqu'un entraînement tourne à côté.
                        policies.pop(mode, None)
                    obs, info, rng = _reset(env, mode, seed)
                    if relay is not None:
                        relay.reset()
                    done, action, total_reward = False, None, 0.0
                    if window:
                        if compare and key == ord("D"):
                            _reset_camera(window.cam, obs, info)
                        else:
                            _frame_descent(window.cam, obs, info)

            if not done and (not paused or single_step):
                policy = policies.get(mode)
                if compare and mode in paths:
                    key = (mode, stage)
                    if key not in policies:
                        policies[key] = _load_policy(mode, paths[mode][stage])
                    policy = policies[key]
                control = args.control
                if compare and mode in direct_paths:
                    if mode not in policies:
                        policies[mode] = _load_policy(
                            DIRECT_MODES[mode], direct_paths[mode], direct_phase=args.phase
                        )
                    policy, control = policies[mode], "direct"
                action = (
                    relay.command(obs, info)
                    if relay and mode == "learned"
                    else _action(mode, obs, rng, policy, control)
                )
                if env.action_space.shape == (6,) and len(action) == 3:
                    # Les scénarios manuels de la démo gardent le RCS au neutre.
                    action = (*action, 0.0, 0.0, 0.0)
                obs, reward, terminated, truncated, info = env.step(action)
                if relay and mode == "learned":
                    info["handover_time_s"] = relay.handover_time_s
                total_reward += reward
                done = terminated or truncated
                if window:
                    _frame_descent(window.cam, obs, info)
                if capture:
                    frame_step += 1
                    if frame_step % 2 == 0 or done:
                        _frame_descent(camera, obs, info)
                        capture.capture(env, camera, recording_mode, obs, action, info, heading=heading)
                    if done:
                        capture.save(
                            {
                                "phase": args.phase,
                                "seed": seed,
                                "mode": mode,
                                "algo": args.algo,
                                "model": str(args.model) if args.model else None,
                                "relay_model": str(args.relay_model) if args.relay_model else None,
                                "return": total_reward,
                                "barge_xy_m": [0.0, 0.0],
                                "barge_velocity_m_s": [0.0, 0.0],
                                "thrust_n": float(np.linalg.norm(engine_force(env))),
                                **info,
                            }
                        )
                        print(f"GIF : {args.gif} | Rapport : {args.gif.with_suffix('.json')}")
                if done:
                    if compare:
                        results[mode] = info
                        label = COMPARISON_LABELS[mode]
                        if mode in paths:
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
                        mode = tuple(shortcuts.values())[len(results)]
                        obs, info, rng = _reset(env, mode, seed)
                        done = False
            if window:
                force = engine_force(env)
                with window.lock():
                    window.user_scn.ngeom = 0
                    draw_flame(window.user_scn, env, force)
                _draw_hud(
                    window,
                    COMPARISON_LABELS[mode] if compare else mode,
                    obs,
                    action,
                    info,
                    paused,
                    np.linalg.norm(force),
                    controls=comparison_controls if compare else None,
                    comparison=(args.phase, seed, results, stage, stages, direct_paths, start_label)
                    if compare
                    else None,
                )
                # Cadence le rendu en temps réel et retire le temps passé à calculer l'image.
                sleep(max(0, CONTROL_DT_S - (perf_counter() - frame_start)))


if __name__ == "__main__":
    main()

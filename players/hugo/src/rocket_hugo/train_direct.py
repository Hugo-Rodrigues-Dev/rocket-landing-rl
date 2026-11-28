"""Entraîne et mesure un agent 3D sans pilote de référence dans la boucle."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
from stable_baselines3 import PPO, SAC

from rocket_hugo.direct_curriculum import (
    APPROACH_LEVELS,
    BRAKING_LEVELS,
    CURRICULUM_SEEDS,
    LEVELS,
    REFERENCE_GAMMA,
    REFERENCE_LEVELS,
    DirectCurriculum,
)
from rocket_hugo.landing_experiment import evaluate
from rocket_hugo.phases import OFFICIAL_SEEDS, PHASES

ALGORITHMS = {"ppo": PPO, "sac": SAC}
PROMOTION_SCORE = 16


# Configure une exploration adaptée à des commandes continues sensibles aux petits angles.
def _make_model(algo, env, seed, contact_focus=False):
    params = dict(seed=seed, gamma=REFERENCE_GAMMA, learning_rate=3e-4, device="cpu", batch_size=128)
    policy_kwargs = {"net_arch": [64, 64]}
    if env.reference:
        # Réglages de référence Mathis, en gardant un seul simulateur Hugo.
        params["batch_size"] = 256
        policy_kwargs["net_arch"] = [256, 256]
        if algo == "ppo":
            policy_kwargs["log_std_init"] = -0.5
            return PPO("MlpPolicy", env, n_steps=1024, n_epochs=10, policy_kwargs=policy_kwargs, **params)
        return SAC(
            "MlpPolicy", env, learning_starts=10_000, ent_coef="auto", policy_kwargs=policy_kwargs, **params
        )
    if algo == "ppo":
        policy_kwargs["log_std_init"] = -1.8
        model = PPO("MlpPolicy", env, n_steps=1024, n_epochs=8, policy_kwargs=policy_kwargs, **params)
        if contact_focus:
            # Initialise une préférence globale pour une poussée basse et davantage d'exploration verticale.
            # Toutes ces valeurs sont ensuite apprises et ne dépendent d'aucun pilote ou état.
            with torch.no_grad():
                model.policy.action_net.bias[0] = -0.4
                model.policy.log_std[:] = torch.tensor((-0.9, -2.3, -2.3))
        return model
    return SAC(
        "MlpPolicy",
        env,
        learning_starts=512,
        train_freq=4,
        ent_coef=0.03,
        policy_kwargs=policy_kwargs,
        **params,
    )


# Joue le réseau déterministe, sans modifier ses commandes en fonction d'un pilote externe.
def evaluate_model(
    model,
    level,
    seeds,
    *,
    contact_focus=False,
    brake_focus=False,
    attitude_focus=False,
    approach=False,
    braking=False,
    reference=False,
    blend=1.0,
):
    env = DirectCurriculum(
        level,
        contact_focus=contact_focus,
        brake_focus=brake_focus,
        attitude_focus=attitude_focus,
        approach=approach,
        braking=braking,
        reference=reference,
        blend=blend,
    )
    report = evaluate(env, lambda obs: model.predict(obs, deterministic=True)[0], seeds)
    episodes = report["episodes"]
    report["median_final_distance_m"] = median(episode["distance_to_center_m"] for episode in episodes)
    report["deck_contacts"] = sum(episode["impact_vertical_m_s"] is not None for episode in episodes)
    report["median_peak_tilt_deg"] = median(episode["peak_tilt_deg"] for episode in episodes)
    report["tilt_out_of_bounds"] = sum(
        episode["outcome"] == "out_of_bounds" and episode["peak_tilt_deg"] >= 60 for episode in episodes
    )
    return report


# Publie une sauvegarde complète que MuJoCo peut lire pendant le bloc suivant.
def _save_latest(model, directory):
    pending = directory / "latest-in-progress.zip"
    model.save(pending)
    pending.replace(directory / "latest.zip")


# Progresse de palier quand le réseau réussit 16 poses sur 20 en développement.
def train(args):
    env = DirectCurriculum(
        args.level,
        mix_previous=True,
        contact_focus=args.contact_focus or args.approach or args.braking,
        brake_focus=args.brake_focus,
        attitude_focus=args.attitude_focus,
        approach=args.approach,
        braking=args.braking,
        reference=args.reference,
        blend=0.5 if args.bridge and args.level > 0 else 1.0,
    )
    target_level = len(env.levels) - 1
    if args.resume:
        overrides = {"learning_rate": 1e-4} if env.approach or env.reference else {}
        model = ALGORITHMS[args.algo].load(args.resume, env=env, device="cpu", seed=args.seed, **overrides)
        if args.algo == "sac":
            # Un fichier SB3 conserve les réseaux et l'optimiseur, pas la mémoire des transitions.
            # Laisse le comportement actuel remplir la nouvelle mémoire avant de reprendre les mises à jour.
            model.learning_starts = model.num_timesteps + 4096
    else:
        model = _make_model(args.algo, env, args.seed, args.contact_focus)
    args.out.mkdir(parents=True, exist_ok=False)
    config = {
        "algo": args.algo,
        "seed": args.seed,
        "initial_level": args.level,
        "budget": args.steps,
        "block": args.block,
        "contact_focus": args.contact_focus,
        "brake_focus": args.brake_focus,
        "attitude_focus": args.attitude_focus,
        "approach": args.approach,
        "braking": args.braking,
        "reference": args.reference,
        "bridge": args.bridge,
        "resume": str(args.resume) if args.resume else None,
    }
    (args.out / "run.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    history = []
    best = None
    for remaining in range(args.steps, 0, -args.block):
        model.learn(total_timesteps=min(args.block, remaining), reset_num_timesteps=False)
        result = evaluate_model(
            model,
            env.level,
            CURRICULUM_SEEDS,
            contact_focus=env.contact_focus,
            brake_focus=args.brake_focus,
            attitude_focus=args.attitude_focus,
            approach=args.approach,
            braking=args.braking,
            reference=args.reference,
            blend=env.blend,
        )
        metrics = {
            "steps": model.num_timesteps,
            "level": env.level,
            "blend": env.blend,
            **{key: value for key, value in result.items() if key != "episodes"},
        }
        history.append(metrics)
        if env.approach or env.reference:
            _save_latest(model, args.out)
        print(
            f"{args.algo} s{args.seed} | {model.num_timesteps} | palier {env.level} ({env.blend:g}) : "
            f"{result['landed']}/20, {result['deck_contacts']} contacts, "
            f"distance finale médiane {result['median_final_distance_m']:.1f} m {result['outcomes']}",
            flush=True,
        )
        # Conserve aussi la meilleure version observée pour diagnostiquer les régressions.
        distance = result["median_distance_m"]
        if distance is None and (env.approach or env.reference):
            distance = result["median_final_distance_m"]
        score = (
            env.level,
            env.blend,
            result["landed"],
            result["deck_contacts"] if env.approach or env.reference else 0,
            -result["tilt_out_of_bounds"],
            -(distance or 0),
            -result["median_peak_tilt_deg"],
        )
        if best is None or score > best:
            best = score
            model.save(args.out / "best.zip")
        if env.level == target_level and env.blend == 1 and result["landed"] >= 19:
            # Vérifie le transfert sur des graines qui n'ont pas servi aux promotions.
            development = evaluate_model(model, len(LEVELS) - 1, PHASES[0].development_seeds)
            metrics["development_landed"] = development["landed"]
            if development["landed"] >= 19:
                model.save(args.out / "contract-candidate.zip")
                break
        if result["landed"] >= PROMOTION_SCORE:
            if env.blend < 1:
                env.blend = 1.0
            elif env.level < target_level:
                if args.braking or args.reference:
                    model.save(args.out / f"passed-level-{env.level}.zip")
                env.level += 1
                env.blend = 0.5 if args.bridge else 1.0
        (args.out / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    model.save(args.out / "final.zip")
    (args.out / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")


# Sépare le lancement d'un entraînement de l'évaluation d'un fichier sauvegardé.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algo", choices=ALGORITHMS, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=131072)
    parser.add_argument("--block", type=int, default=16384)
    parser.add_argument("--level", type=int, default=0)
    curriculum = parser.add_mutually_exclusive_group()
    curriculum.add_argument(
        "--approach",
        action="store_true",
        help="Entraîne à hauteur complète avec un décalage croissant et une récompense de recentrage.",
    )
    curriculum.add_argument(
        "--braking", action="store_true", help="Travaille le freinage près du pont puis augmente la hauteur."
    )
    curriculum.add_argument(
        "--reference",
        action="store_true",
        help="Utilise le potentiel et les réglages inspirés de Mathis, avec une progression plus fine.",
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument(
        "--resume", type=Path, help="Reprend les poids et l'optimiseur depuis un modèle direct."
    )
    evaluation_split = parser.add_mutually_exclusive_group()
    evaluation_split.add_argument("--development", action="store_true")
    evaluation_split.add_argument("--official", action="store_true")
    parser.add_argument(
        "--brake-focus", action="store_true", help="Pénalise les descentes difficiles à freiner."
    )
    parser.add_argument(
        "--attitude-focus", action="store_true", help="Pénalise les basculements et les rotations rapides."
    )
    parser.add_argument(
        "--bridge", action="store_true", help="Insère un départ intermédiaire entre les paliers."
    )
    parser.add_argument(
        "--contact-focus", action="store_true", help="Récompense le contact et la stabilisation."
    )
    args = parser.parse_args()
    levels = BRAKING_LEVELS if args.braking else APPROACH_LEVELS if args.approach else LEVELS
    if args.reference:
        levels = REFERENCE_LEVELS
    if not 0 <= args.level < len(levels):
        parser.error(f"--level doit être entre 0 et {len(levels) - 1} pour ce curriculum.")
    torch.set_num_threads(1)
    if args.model:
        if args.resume:
            parser.error("--model sert à évaluer ; --resume sert à entraîner.")
        if args.bridge and (args.development or args.official or args.level == 0):
            parser.error("--bridge exige un --level supérieur à 0 hors des lots complets.")
        model = ALGORITHMS[args.algo].load(args.model, device="cpu")
        level = args.level
        seeds = CURRICULUM_SEEDS
        if args.development or args.official:
            level = len(levels) - 1
            seeds = OFFICIAL_SEEDS if args.official else PHASES[0].development_seeds
        report = evaluate_model(
            model,
            level,
            seeds,
            contact_focus=args.contact_focus or args.approach or args.braking,
            brake_focus=args.brake_focus,
            attitude_focus=args.attitude_focus,
            approach=args.approach,
            braking=args.braking,
            reference=args.reference,
            blend=0.5 if args.bridge else 1.0,
        )
        text = json.dumps(report, indent=2) + "\n"
        if args.out:
            args.out.write_text(text, encoding="utf-8")
        print(json.dumps({key: value for key, value in report.items() if key != "episodes"}, indent=2))
    else:
        if args.development or args.official:
            parser.error("--development et --official exigent --model.")
        if args.out is None or not 0 <= args.seed < 1000:
            parser.error("L'entraînement exige --out et une graine entre 0 et 999.")
        if min(args.steps, args.block) <= 0 or args.steps % 1024 or args.block % 1024:
            parser.error("--steps et --block doivent être des multiples positifs de 1024.")
        train(args)


if __name__ == "__main__":
    main()

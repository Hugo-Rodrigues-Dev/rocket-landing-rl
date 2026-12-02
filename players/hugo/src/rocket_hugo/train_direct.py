"""Entraîne et mesure un agent 3D sans pilote de référence dans la boucle."""

import argparse
import json
import subprocess
import sys
from itertools import repeat
from math import isfinite, log
from pathlib import Path
from shutil import copyfile
from statistics import median
from time import monotonic

import numpy as np
import torch
from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.noise import NormalActionNoise

from rocket_hugo.direct_curriculum import (
    APPROACH_LEVELS,
    BRAKING_LEVELS,
    CONE_GAMMA,
    CONE_LEVELS,
    CURRICULUM_SEEDS,
    DIRECT_FEATURES,
    LEVELS,
    MOVING_DECK_PRACTICE_SHARE,
    REFERENCE_GAMMA,
    REFERENCE_LEVELS,
    DirectCurriculum,
    uses_deck_velocity,
)
from rocket_hugo.landing_experiment import evaluate
from rocket_hugo.phase2_env import ContractFuelBargeEnv
from rocket_hugo.phases import OFFICIAL_SEEDS, PHASES

ALGORITHMS = {"ppo": PPO, "sac": SAC, "td3": TD3}
CONTRIB_ALGORITHMS = ("tqc", "trpo")
DIRECT_ALGORITHMS = (*ALGORITHMS, *CONTRIB_ALGORITHMS)
PROMOTION_SCORE = 16
FULL_CHECK_INTERVAL = 16
REPLAY_WARMUP_STEPS = 4096
NIGHT_LOW_SCORE = 5
NIGHT_LOW_LIMIT = 3


# Permet de reprendre l'apprentissage de SAC avec des réglages distincts pour l'acteur.
class DirectSAC(SAC):
    policy_warmup = False
    actor_learning_rate = None

    # Peut remplir la mémoire avec les actions stochastiques du réseau chargé.
    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        threshold = 0 if self.policy_warmup else learning_starts
        return super()._sample_action(threshold, action_noise, n_envs)

    # SB3 réapplique son taux partagé à chaque mise à jour. Seul l'acteur reçoit le taux distinct.
    def _update_learning_rate(self, optimizers):
        super()._update_learning_rate(optimizers)
        if self.actor_learning_rate is not None:
            for group in self.actor.optimizer.param_groups:
                group["lr"] = self.actor_learning_rate


# Ralentit les mises à jour de l'acteur sans changer le taux des critiques TD3.
class DirectTD3(TD3):
    actor_learning_rate = None
    policy_warmup = False

    # Lors d'une reprise, collecte avec le modèle chargé et son bruit d'exploration.
    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        threshold = 0 if self.policy_warmup else learning_starts
        return super()._sample_action(threshold, action_noise, n_envs)

    # SB3 fixe d'abord son taux commun, puis applique le taux propre à l'acteur.
    def _update_learning_rate(self, optimizers):
        super()._update_learning_rate(optimizers)
        if self.actor_learning_rate is not None:
            for group in self.actor.optimizer.param_groups:
                group["lr"] = self.actor_learning_rate


# Charge le paquet optionnel uniquement pour TQC et TRPO.
def get_algorithm(algo):
    if algo in CONTRIB_ALGORITHMS:
        from sb3_contrib import TQC, TRPO

        return {"tqc": TQC, "trpo": TRPO}[algo]
    return ALGORITHMS[algo]


# Configure une exploration adaptée à des commandes continues sensibles aux petits angles.
def _make_model(algo, env, seed, contact_focus=False, learning_rate=3e-4, gamma=REFERENCE_GAMMA):
    params = dict(seed=seed, gamma=gamma, learning_rate=learning_rate, device="cpu", batch_size=128)
    policy_kwargs = {"net_arch": [64, 64]}
    if algo == "trpo":
        policy_kwargs["log_std_init"] = -1.8
        return get_algorithm(algo)("MlpPolicy", env, n_steps=1024, policy_kwargs=policy_kwargs, **params)
    if algo == "td3":
        # Le bruit explore les trois commandes normalisées pendant la collecte.
        noise = NormalActionNoise(
            mean=np.zeros(env.action_space.shape), sigma=np.full(env.action_space.shape, 0.1)
        )
        return TD3(
            "MlpPolicy",
            env,
            learning_starts=512,
            train_freq=4,
            action_noise=noise,
            policy_kwargs=policy_kwargs,
            **params,
        )
    if algo == "tqc":
        # Reprend les réglages de départ de SAC pour comparer les deux critiques.
        return get_algorithm(algo)(
            "MlpPolicy",
            env,
            learning_starts=512,
            train_freq=4,
            ent_coef=0.03,
            policy_kwargs=policy_kwargs,
            **params,
        )
    if env.reference:
        # Réglages de référence Mathis, en gardant un seul simulateur Hugo.
        params["batch_size"] = 256
        policy_kwargs["net_arch"] = [256, 256]
        if algo == "ppo":
            policy_kwargs["log_std_init"] = -0.5
            if env.cone_guidance:
                params["ent_coef"] = 0.005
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


# Compare les deux optimisations avec les poids initiaux du même pilote autonome.
def _init_trpo_from_ppo(path, env, seed, learning_rate, gamma=None):
    source = PPO.load(path, device="cpu")
    if source.observation_space != env.observation_space or source.action_space != env.action_space:
        raise ValueError("Le PPO source doit utiliser les mêmes observations et actions directes.")
    model = get_algorithm("trpo")(
        source.policy_class,
        env,
        seed=seed,
        device="cpu",
        learning_rate=learning_rate,
        gamma=source.gamma if gamma is None else gamma,
        gae_lambda=source.gae_lambda,
        n_steps=source.n_steps,
        batch_size=source.batch_size,
        target_kl=0.001,
        policy_kwargs=source.policy_kwargs,
    )
    model.policy.load_state_dict(source.policy.state_dict())
    return model


# Active la température apprise après chargement, en conservant les réseaux et leurs optimiseurs.
def _enable_sac_auto_alpha(model, initial_alpha):
    model.ent_coef = f"auto_{initial_alpha}"
    model.ent_coef_tensor = None
    model.log_ent_coef = torch.tensor([log(initial_alpha)], device=model.device, requires_grad=True)
    model.ent_coef_optimizer = torch.optim.Adam([model.log_ent_coef], lr=model.lr_schedule(1))


# Reprend un agent en initialisant à zéro les poids des nouvelles mesures.
def _resume_with_observations(algorithm, path, env, **overrides):
    model = algorithm.load(path, device="cpu", **overrides)
    if (
        model.observation_space.shape == env.observation_space.shape
        and model.action_space == env.action_space
    ):
        model.set_env(env)
        return model
    old_size = model.observation_space.shape[0]
    new_size = env.observation_space.shape[0]
    old_actions = model.action_space.shape[0]
    new_actions = env.action_space.shape[0]
    compatible = (old_size == DIRECT_FEATURES and DIRECT_FEATURES < new_size <= DIRECT_FEATURES + 3) or (
        old_size in (DIRECT_FEATURES + 1, DIRECT_FEATURES + 2) and new_size == DIRECT_FEATURES + 3
    )
    if new_actions == 6 and algorithm is PPO:
        compatible = old_actions in (3, 6) and old_size in (15, 16, 17, 18, 23, 25) and old_size <= new_size
    elif old_actions != new_actions:
        compatible = False
    if not compatible:
        raise ValueError("La reprise attend un agent direct compatible avec les mesures de la phase.")

    weights = model.policy.state_dict()
    model.observation_space = env.observation_space
    model.action_space = env.action_space
    model.set_env(env)
    # Reconstruit les réseaux, les optimiseurs et les tampons pour les nouvelles dimensions.
    model._setup_model()
    for name, target in model.policy.state_dict().items():
        source = weights[name]
        if source.shape != target.shape:
            if old_actions != new_actions and name in ("action_net.weight", "action_net.bias", "log_std"):
                replacement = torch.zeros_like(target)
                replacement[:old_actions] = source
                if name == "log_std":
                    replacement[old_actions:] = -1.5
                weights[name] = replacement
                continue
            # Les critiques hors politique concatènent les actions après les observations.
            expected_widths = (old_size, old_size + old_actions)
            if source.ndim != 2 or source.shape[1] not in expected_widths:
                raise ValueError(f"Entrée réseau incompatible avec le transfert : {name}")
            # Un ancien PPO de phase 2 voyait le carburant avant les mesures du pont.
            prefix = source[:, :old_size]
            added_velocity = 0
            if old_size == DIRECT_FEATURES + 1 and new_size >= DIRECT_FEATURES + 3:
                prefix = torch.cat(
                    (prefix[:, :-1], prefix.new_zeros((prefix.shape[0], 2)), prefix[:, -1:]), dim=1
                )
                added_velocity = 2
            prefix = torch.nn.functional.pad(prefix, (0, new_size - old_size - added_velocity))
            weights[name] = torch.cat((prefix, source[:, old_size:]), dim=1)
    model.policy.load_state_dict(weights)
    return model


# Garde le point d'entrée PPO utilisé par les transferts existants.
def _resume_ppo(path, env, **overrides):
    return _resume_with_observations(PPO, path, env, **overrides)


# Joue le réseau déterministe, sans modifier ses commandes en fonction d'un pilote externe.
def evaluate_model(
    model,
    level,
    seeds,
    *,
    phase=0,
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
    blend=1.0,
):
    env = DirectCurriculum(
        level,
        phase=phase,
        legacy_phase2=phase == 2 and model.action_space.shape == (3,),
        observe_deck_velocity=uses_deck_velocity(model.observation_space.shape, phase),
        contact_focus=contact_focus,
        brake_focus=brake_focus,
        attitude_focus=attitude_focus,
        finish_focus=finish_focus,
        settle_focus=settle_focus,
        touchdown_focus=touchdown_focus,
        impact_focus=impact_focus,
        approach=approach,
        braking=braking,
        reference=reference,
        cone_guidance=cone_guidance,
        blend=blend,
    )
    env.gamma = getattr(model, "gamma", env.gamma)
    report = evaluate(env, lambda obs: model.predict(obs, deterministic=True)[0], seeds)
    episodes = report["episodes"]
    report["median_final_distance_m"] = median(episode["distance_to_center_m"] for episode in episodes)
    report["deck_contacts"] = sum(episode["impact_vertical_m_s"] is not None for episode in episodes)
    report["median_peak_tilt_deg"] = median(episode["peak_tilt_deg"] for episode in episodes)
    report["tilt_out_of_bounds"] = sum(
        episode["outcome"] == "out_of_bounds" and episode["peak_tilt_deg"] >= 60 for episode in episodes
    )
    return report


# Publie le fichier une fois son écriture terminée et garde la copie source si le remplacement est bloqué.
def _publish_file(pending, target):
    try:
        pending.replace(target)
    except PermissionError:
        # Certains dossiers Windows autorisent l'écriture mais refusent le remplacement.
        try:
            copyfile(pending, target)
        except KeyboardInterrupt:
            copyfile(pending, target)
            raise


# Prépare le modèle avant de le publier pour le visualiseur.
def _save_checkpoint(model, directory, name):
    pending = directory / f"{name}-in-progress.zip"
    model.save(pending)
    _publish_file(pending, directory / f"{name}.zip")


# Rejoue le checkpoint publié avec un départ constant, dans un processus de rendu séparé.
def _save_best_full(model, args):
    _save_checkpoint(model, args.out, "best-full")
    if args.gif_seed is None:
        return
    destination = args.out / "gifs" / f"{model.num_timesteps:09d}.gif"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "rocket_hugo.demo_3d",
            "--mode",
            "learned",
            "--algo",
            args.algo,
            "--phase",
            str(args.phase),
            "--control",
            "direct",
            "--direct-level",
            str(len(LEVELS) - 1),
            "--seed",
            str(args.gif_seed),
            "--model",
            str(args.out / "best-full.zip"),
            "--gif",
            str(destination),
            *(["--legacy-phase2"] if args.phase == 2 and model.action_space.shape == (3,) else []),
        ],
        check=False,
    )
    if result.returncode:
        print(f"GIF indisponible ({destination}). L'apprentissage continue.", flush=True)


# Conserve l'historique du dernier bloc même si l'arrêt intervient pendant une écriture.
def _save_history(directory, history):
    pending = directory / "history-in-progress.json"
    pending.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    _publish_file(pending, directory / "history.json")


# Restaure les réseaux et optimiseurs sans remettre à zéro le budget déjà consommé.
def _restore_off_policy(model, env, path, seed):
    overrides = {}
    if getattr(model, "n_steps", 1) > 1:
        overrides.update(replay_buffer_class=None, replay_buffer_kwargs={})
    restored = type(model).load(path, env=env, device="cpu", seed=seed, **overrides)
    restored.num_timesteps = model.num_timesteps
    restored.learning_starts = restored.num_timesteps + REPLAY_WARMUP_STEPS
    return restored


# Classe les sauvegardes sur le même lot de départs complets.
def _full_score(report):
    return report["landed"], report["deck_contacts"], -report["median_final_distance_m"]


# Archive le candidat exact avant de le transmettre à la phase suivante.
def _night_validation(model, args):
    phase = PHASES[args.phase]
    report = evaluate_model(model, len(LEVELS) - 1, OFFICIAL_SEEDS, phase=args.phase)
    name = f"official-{model.num_timesteps}"
    _save_checkpoint(model, args.out, name)
    report.update(phase=args.phase, model_steps=model.num_timesteps, checkpoint=f"{name}.zip")
    report_text = json.dumps(report, indent=2) + "\n"
    (args.out / f"{name}.json").write_text(report_text, encoding="utf-8")
    best_report = args.out / "best-official.json"
    previous = json.loads(best_report.read_text(encoding="utf-8")) if best_report.is_file() else None
    if previous is None or _full_score(report) > _full_score(previous):
        pending = args.out / "best-official-in-progress.json"
        pending.write_text(report_text, encoding="utf-8")
        _publish_file(pending, best_report)
    print(f"Phase {args.phase}, contrôle officiel : {report['landed']}/100.", flush=True)
    if report["landed"] >= phase.success_threshold:
        _save_checkpoint(model, args.out, "validated")
        return args.out / "validated.zip"
    return None


# Progresse de palier quand le réseau réussit 16 poses sur 20 en développement.
def train(args):
    env = DirectCurriculum(
        args.level,
        phase=args.phase,
        legacy_phase2=args.algo != "ppo",
        fuel_cost=args.fuel_cost,
        mix_previous=True,
        contact_focus=args.contact_focus or args.approach or args.braking,
        brake_focus=args.brake_focus,
        attitude_focus=args.attitude_focus,
        finish_focus=args.finish_focus,
        settle_focus=args.settle_focus,
        touchdown_focus=args.touchdown_focus,
        impact_focus=args.impact_focus,
        approach=args.approach,
        braking=args.braking,
        reference=args.reference,
        cone_guidance=args.cone_guidance,
        high_starts=args.high_starts,
        moving_deck_practice=args.moving_deck_practice,
        observe_deck_velocity=args.observe_deck_velocity,
        moving_deck_practice_share=args.moving_deck_practice_share or MOVING_DECK_PRACTICE_SHARE,
        blend=0.5 if args.bridge and args.level > 0 else 1.0,
    )
    target_level = len(env.levels) - 1
    monitor_full = args.high_starts or args.cone_guidance
    if args.resume:
        overrides = {"learning_rate": 1e-4} if env.approach or env.reference else {}
        if args.learning_rate is not None:
            overrides["learning_rate"] = args.learning_rate
        if args.gamma is not None:
            overrides["gamma"] = args.gamma
        reward_steps = args.sac_reward_steps if args.algo == "sac" else args.td3_reward_steps
        if reward_steps is not None:
            # Le ZIP mémorise la classe de rejeu. Laisse SB3 choisir celle du nouvel horizon.
            overrides.update(n_steps=reward_steps, replay_buffer_class=None, replay_buffer_kwargs={})
        algorithm = {"sac": DirectSAC, "td3": DirectTD3}.get(args.algo) or get_algorithm(args.algo)
        if args.algo == "ppo" and (args.phase >= 2 or args.observe_deck_velocity):
            model = _resume_ppo(args.resume, env, seed=args.seed, **overrides)
        elif args.phase == 2:
            model = _resume_with_observations(algorithm, args.resume, env, seed=args.seed, **overrides)
        else:
            model = algorithm.load(args.resume, env=env, device="cpu", seed=args.seed, **overrides)
        if args.algo == "sac":
            model.policy_warmup = args.sac_policy_warmup
            model.actor_learning_rate = args.sac_actor_lr
        if args.algo == "td3":
            model.actor_learning_rate = args.td3_actor_lr
            model.policy_warmup = args.td3_policy_warmup
            if args.td3_exploration_noise is not None:
                std = np.full(env.action_space.shape, args.td3_exploration_noise)
                model.action_noise = NormalActionNoise(mean=np.zeros_like(std), sigma=std)
        if args.algo in ("sac", "td3", "tqc"):
            # Un fichier SB3 conserve les réseaux et l'optimiseur, pas la mémoire des transitions.
            # Remplit la nouvelle mémoire avant de reprendre les mises à jour.
            model.learning_starts = model.num_timesteps + REPLAY_WARMUP_STEPS
    elif args.init_from_ppo:
        model = _init_trpo_from_ppo(
            args.init_from_ppo, env, args.seed, args.learning_rate or 3e-4, args.gamma
        )
    else:
        model = _make_model(
            args.algo,
            env,
            args.seed,
            args.contact_focus,
            args.learning_rate or 3e-4,
            gamma=(CONE_GAMMA if args.cone_guidance else REFERENCE_GAMMA)
            if args.gamma is None
            else args.gamma,
        )
    env.gamma = model.gamma
    if args.sac_auto_alpha is not None:
        _enable_sac_auto_alpha(model, args.sac_auto_alpha)
    args.out.mkdir(parents=True, exist_ok=False)
    config = {
        "algo": args.algo,
        "phase": args.phase,
        "fuel_cost_per_kg": args.fuel_cost,
        "suspended_feet": isinstance(env.env, ContractFuelBargeEnv),
        "rcs_enabled": env.action_space.shape == (6,),
        "fuel_initial_kg": getattr(env.env, "initial_fuel_kg", None),
        "seed": args.seed,
        "initial_level": args.level,
        "budget": args.steps,
        "continuous": args.continuous,
        "block": args.block,
        "promotion_streak": args.promotion_streak,
        "learning_rate": args.learning_rate,
        "gamma": model.gamma,
        "sac_actor_lr": args.sac_actor_lr,
        "td3_actor_lr": args.td3_actor_lr,
        "td3_exploration_noise": args.td3_exploration_noise,
        "td3_policy_warmup": args.td3_policy_warmup,
        "sac_reward_steps": model.n_steps if args.algo == "sac" else None,
        "td3_reward_steps": model.n_steps if args.algo == "td3" else None,
        "full_check_interval": args.full_check_interval,
        "min_full_score": args.min_full_score,
        "full_recoveries": args.full_recoveries,
        "night_hours": args.night_hours,
        "sac_ent_coef": model.ent_coef if args.algo == "sac" else None,
        "sac_policy_warmup": args.sac_policy_warmup,
        "contact_focus": args.contact_focus,
        "brake_focus": args.brake_focus,
        "attitude_focus": args.attitude_focus,
        "finish_focus": args.finish_focus,
        "settle_focus": args.settle_focus,
        "touchdown_focus": args.touchdown_focus,
        "impact_focus": args.impact_focus,
        "approach": args.approach,
        "braking": args.braking,
        "reference": args.reference,
        "cone_guidance": args.cone_guidance,
        "gif_seed": args.gif_seed,
        "high_starts": args.high_starts,
        "moving_deck_practice": args.moving_deck_practice,
        "observe_deck_velocity": args.observe_deck_velocity,
        "moving_deck_practice_share": env.moving_deck_practice_share if args.moving_deck_practice else 0,
        "bridge": args.bridge,
        "resume": str(args.resume) if args.resume else None,
        "init_from_ppo": str(args.init_from_ppo) if args.init_from_ppo else None,
    }
    (args.out / "run.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    history = []
    best = None
    best_full = None
    best_full_stage = (env.level, env.blend)
    failed_full_checks = 0
    recoveries = 0
    if args.full_recoveries or (
        args.resume and monitor_full and (args.night_hours or args.algo in ("ppo", "trpo"))
    ):
        baseline = evaluate_model(
            model, len(LEVELS) - 1, PHASES[args.phase].development_seeds, phase=args.phase
        )
        best_full = _full_score(baseline)
        print(f"Sauvegarde de départ conservée : {baseline['landed']}/20 à 80–120 m.", flush=True)
        _save_best_full(model, args)
    candidate_saved = False
    consecutive_passes = 0
    low_checks = eligible_checks = 0
    last_validation = -3
    validated = None
    blocks = (
        repeat(args.block)
        if args.continuous
        else (min(args.block, remaining) for remaining in range(args.steps, 0, -args.block))
    )
    for index, block in enumerate(blocks, start=1):
        if args.night_hours and monotonic() >= args.night_deadline:
            print("Durée de nuit atteinte. Les sauvegardes sont disponibles.", flush=True)
            break
        model.learn(total_timesteps=block, reset_num_timesteps=False)
        result = evaluate_model(
            model,
            env.level,
            CURRICULUM_SEEDS,
            phase=args.phase,
            contact_focus=env.contact_focus,
            brake_focus=args.brake_focus,
            attitude_focus=args.attitude_focus,
            finish_focus=args.finish_focus,
            settle_focus=args.settle_focus,
            touchdown_focus=args.touchdown_focus,
            impact_focus=args.impact_focus,
            approach=args.approach,
            braking=args.braking,
            reference=args.reference,
            cone_guidance=args.cone_guidance,
            blend=env.blend,
        )
        metrics = {
            "steps": model.num_timesteps,
            "level": env.level,
            "blend": env.blend,
            **{key: value for key, value in result.items() if key != "episodes"},
        }
        consecutive_passes = consecutive_passes + 1 if result["landed"] >= PROMOTION_SCORE else 0
        metrics["consecutive_passes"] = consecutive_passes
        alpha_log = ""
        if args.algo == "sac":
            alpha = model.log_ent_coef.detach().exp() if model.ent_coef_optimizer else model.ent_coef_tensor
            metrics["sac_alpha"] = alpha.item()
            alpha_log = f" | alpha {metrics['sac_alpha']:.5g}"
        history.append(metrics)
        if args.continuous or env.approach or env.reference:
            _save_checkpoint(model, args.out, "latest")
        streak_log = ""
        if args.promotion_streak > 1 and env.level < target_level:
            streak_log = f" | série {consecutive_passes}/{args.promotion_streak}"
        print(
            f"{args.algo} s{args.seed} | {model.num_timesteps} | palier {env.level} ({env.blend:g}) : "
            f"{result['landed']}/20, {result['deck_contacts']} contacts, "
            f"distance finale médiane {result['median_final_distance_m']:.1f} m "
            f"{result['outcomes']}{alpha_log}{streak_log}",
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
            _save_checkpoint(model, args.out, "best")
        candidate_ready = (
            not candidate_saved and env.level == target_level and env.blend == 1 and result["landed"] >= 19
        )
        final_block = not args.continuous and index * args.block >= args.steps
        full_check = monitor_full and (index == 1 or index % args.full_check_interval == 0 or final_block)
        if candidate_ready or full_check:
            # Mesure aussi les départs complets indépendamment des promotions du curriculum.
            development = evaluate_model(
                model, len(LEVELS) - 1, PHASES[args.phase].development_seeds, phase=args.phase
            )
            metrics["development_landed"] = development["landed"]
            if monitor_full:
                full_score = _full_score(development)
                if best_full is None or full_score > best_full:
                    best_full = full_score
                    best_full_stage = (env.level, env.blend)
                    _save_best_full(model, args)
                print(
                    f"Phase {args.phase}, départ complet (80–120 m) | {model.num_timesteps} | "
                    f"{development['landed']}/20 poses, {development['deck_contacts']} contacts",
                    flush=True,
                )
                if args.night_hours:
                    # Aux premiers paliers, les départs hauts mesurent le transfert sans sanctionner l'agent.
                    at_target = env.level == target_level and env.blend == 1
                    monitored_score = development["landed"] if at_target else result["landed"]
                    low_checks = low_checks + 1 if monitored_score <= NIGHT_LOW_SCORE else 0
                    metrics["low_checks"] = low_checks
                    if low_checks:
                        print(
                            f"Contrôle faible : {monitored_score}/20 ({low_checks}/{NIGHT_LOW_LIMIT}).",
                            flush=True,
                        )
                        if low_checks == NIGHT_LOW_LIMIT:
                            print("Arrêt de nuit. La meilleure sauvegarde est conservée.", flush=True)
                            break
                        checkpoint = args.out / ("best-full.zip" if at_target else "best.zip")
                        recovery_seed = (args.seed + index) % 1000
                        if args.algo in ("sac", "td3", "tqc"):
                            model = _restore_off_policy(model, env, checkpoint, recovery_seed)
                        else:
                            recovered = type(model).load(
                                checkpoint, env=env, device="cpu", seed=recovery_seed
                            )
                            recovered.num_timesteps = model.num_timesteps
                            model = recovered
                        _save_checkpoint(model, args.out, "latest")
                        eligible_checks = consecutive_passes = 0
                        metrics["recovery_seed"] = recovery_seed
                        _save_history(args.out, history)
                        continue

                    phase = PHASES[args.phase]
                    required = (phase.success_threshold * len(phase.development_seeds) + 99) // 100
                    eligible_checks = eligible_checks + 1 if development["landed"] >= required else 0
                    if eligible_checks >= 2 and index >= last_validation + 3:
                        last_validation = index
                        validated = _night_validation(model, args)
                        if validated is not None:
                            break
                below_floor = args.min_full_score is not None and development["landed"] < args.min_full_score
                failed_full_checks = failed_full_checks + 1 if below_floor else 0
                allowed_failures = 2 if args.full_recoveries else 1
                if failed_full_checks >= allowed_failures:
                    if recoveries >= args.full_recoveries:
                        print(f"Essai arrêté sous le seuil de suivi de {args.min_full_score}/20.", flush=True)
                        break
                    if not final_block:
                        recoveries += 1
                        recovery_seed = (args.seed + recoveries) % 1000
                        env.level, env.blend = best_full_stage
                        model = _restore_off_policy(model, env, args.out / "best-full.zip", recovery_seed)
                        _save_checkpoint(model, args.out, "latest")
                        metrics["recovery_seed"] = recovery_seed
                        failed_full_checks = consecutive_passes = 0
                        print(
                            f"Reprise {recoveries}/{args.full_recoveries} depuis best-full.zip.", flush=True
                        )
            if candidate_ready and development["landed"] >= 19:
                _save_checkpoint(model, args.out, "contract-candidate")
                if not args.continuous:
                    break
                candidate_saved = True
        if consecutive_passes >= args.promotion_streak:
            consecutive_passes = 0
            if env.blend < 1:
                env.blend = 1.0
                low_checks = 0
            elif env.level < target_level:
                if args.braking or env.reference:
                    model.save(args.out / f"passed-level-{env.level}.zip")
                env.level += 1
                env.blend = 0.5 if args.bridge else 1.0
                low_checks = 0
        _save_history(args.out, history)
    model.save(args.out / "final.zip")
    _save_history(args.out, history)
    return validated


# Une seule durée couvre toute la suite de phases et chaque transfert repart du ZIP validé.
def _train_night(args):
    root = args.out
    root.mkdir(parents=True, exist_ok=False)
    args.night_deadline = monotonic() + 3600 * args.night_hours
    args.continuous = True
    while monotonic() < args.night_deadline:
        args.out = root / f"phase-{args.phase}"
        validated = train(args)
        if validated is None:
            return
        if args.phase + 1 not in PHASES:
            print(f"Phase {args.phase} validée. Dernière phase du contrat atteinte.", flush=True)
            return
        if args.phase == 2 and args.algo != "ppo":
            print("Phase 2 validée. Le transfert vers la phase 3 est disponible avec PPO.", flush=True)
            return
        if monotonic() >= args.night_deadline:
            print("Durée de nuit atteinte après la validation.", flush=True)
            return
        args.phase += 1
        args.level = 6 if args.phase == 1 else 4
        args.resume = validated
        args.init_from_ppo = None
        args.bridge = False
        args.moving_deck_practice = args.phase == 1
        args.moving_deck_practice_share = 0.2 if args.moving_deck_practice else None
        if args.gif_seed is not None:
            args.gif_seed = PHASES[args.phase].development_seeds.start
        print(f"Phase précédente validée. Démarrage de la phase {args.phase}.", flush=True)


# Sépare le lancement d'un entraînement de l'évaluation d'un fichier sauvegardé.
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algo", choices=DIRECT_ALGORITHMS, required=True)
    parser.add_argument("--phase", type=int, choices=PHASES, default=0)
    parser.add_argument("--fuel-cost", type=float, default=0.0, help="Pénalité par kg brûlé (phases 2 à 4).")
    parser.add_argument("--seed", type=int, default=0)
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--steps", type=int, help="Nombre de décisions à ajouter. Par défaut : 131072.")
    budget.add_argument(
        "--continuous", action="store_true", help="Entraîne sans limite de décisions, jusqu'à Ctrl+C."
    )
    budget.add_argument("--night-hours", type=float, help="Durée totale avec reprise et passage de phase.")
    parser.add_argument("--block", type=int, default=16384)
    parser.add_argument("--full-check-interval", type=int, default=FULL_CHECK_INTERVAL)
    parser.add_argument(
        "--min-full-score", type=int, help="Arrête l'essai sous ce score sur les départs complets."
    )
    parser.add_argument(
        "--full-recoveries",
        type=int,
        default=0,
        help="Nombre de reprises depuis le meilleur modèle après deux contrôles sous le seuil.",
    )
    parser.add_argument(
        "--promotion-streak",
        type=int,
        default=1,
        help="Contrôles consécutifs à 16/20 requis pour monter de palier.",
    )
    parser.add_argument("--learning-rate", type=float, help="Fixe le taux d'apprentissage de cet essai.")
    parser.add_argument("--gamma", type=float, help="Facteur d'actualisation par décision pour PPO et TRPO.")
    parser.add_argument(
        "--sac-actor-lr", type=float, help="Fixe séparément le taux de l'acteur lors d'une reprise SAC."
    )
    parser.add_argument("--td3-actor-lr", type=float, help="Fixe le taux de l'acteur lors d'une reprise TD3.")
    parser.add_argument(
        "--td3-policy-warmup",
        action="store_true",
        help="Collecte les premières transitions avec la politique TD3 chargée et son bruit.",
    )
    parser.add_argument(
        "--td3-exploration-noise",
        type=float,
        help="Écart-type du bruit d'exploration sur les commandes normalisées à la reprise de TD3.",
    )
    parser.add_argument(
        "--td3-reward-steps",
        type=int,
        help="Nombre de récompenses successives utilisées par les critiques lors d'une reprise TD3.",
    )
    parser.add_argument(
        "--sac-reward-steps",
        type=int,
        help="Nombre de récompenses successives utilisées par le critique lors d'une reprise SAC.",
    )
    parser.add_argument(
        "--sac-auto-alpha",
        type=float,
        metavar="ALPHA_INITIAL",
        help="Active l'ajustement automatique de l'entropie SAC en partant de cette valeur.",
    )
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
    curriculum.add_argument(
        "--cone-guidance",
        action="store_true",
        help="Utilise le cône d'approche et le curriculum mixte, avec la poussée sous contrôle du réseau.",
    )
    parser.add_argument(
        "--high-starts",
        action="store_true",
        help="Avec --braking, mélange 10 % de départs hauts et évalue régulièrement les départs complets.",
    )
    parser.add_argument(
        "--moving-deck-practice",
        action="store_true",
        help="Consacre 40 % des départs d'entraînement de phase 1 aux appuis près du pont mobile.",
    )
    parser.add_argument(
        "--moving-deck-practice-share",
        type=float,
        help="Part des départs proches du pont avec --moving-deck-practice. Par défaut : 0,4.",
    )
    parser.add_argument(
        "--observe-deck-velocity",
        action="store_true",
        help="Ajoute au PPO direct les deux composantes mesurées de la vitesse du pont.",
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--gif-seed", type=int, help="Exporte un GIF par meilleur modèle sur un départ fixe.")
    parser.add_argument("--model", type=Path)
    parser.add_argument(
        "--init-from-ppo",
        type=Path,
        help="Initialise les poids d'un TRPO direct depuis un PPO direct aux mêmes entrées.",
    )
    parser.add_argument(
        "--resume", type=Path, help="Reprend les poids et l'optimiseur depuis un modèle direct."
    )
    parser.add_argument(
        "--sac-policy-warmup",
        action="store_true",
        help="À la reprise de SAC, collecte les premières transitions avec la politique chargée.",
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
        "--finish-focus",
        action="store_true",
        help="Pénalise la remontée, le retard en altitude et le manque d'appui après le contact.",
    )
    parser.add_argument(
        "--settle-focus",
        action="store_true",
        help="Pénalise le mouvement relatif, la rotation et le manque d'appui après le premier contact.",
    )
    parser.add_argument(
        "--touchdown-focus",
        action="store_true",
        help="Pénalise l'attente près du pont avant le premier contact.",
    )
    parser.add_argument(
        "--impact-focus",
        action="store_true",
        help="Pénalise les impacts durs et les descentes rapides près du pont.",
    )
    parser.add_argument(
        "--bridge", action="store_true", help="Insère un départ intermédiaire entre les paliers."
    )
    parser.add_argument(
        "--contact-focus", action="store_true", help="Récompense le contact et la stabilisation."
    )
    args = parser.parse_args(argv)
    if not isfinite(args.fuel_cost) or args.fuel_cost < 0:
        parser.error("--fuel-cost exige un coefficient fini et positif ou nul.")
    if args.fuel_cost and (args.phase < 2 or args.model):
        parser.error("--fuel-cost exige un entraînement en phase 2, 3 ou 4.")
    if args.phase >= 3 and args.algo != "ppo":
        parser.error("Les entraînements directs des phases 3 et 4 utilisent PPO.")
    if args.night_hours is not None and (
        not isfinite(args.night_hours)
        or args.night_hours <= 0
        or args.model
        or not (args.high_starts or args.cone_guidance)
        or args.min_full_score is not None
    ):
        parser.error(
            "--night-hours exige une durée positive et des contrôles complets, avec son propre seuil."
        )
    if args.gif_seed is not None and (args.model or not (args.high_starts or args.cone_guidance)):
        parser.error("--gif-seed exige un entraînement avec --high-starts ou --cone-guidance.")
    if args.observe_deck_velocity and (args.algo != "ppo" or args.phase not in (1, 2) or args.model):
        parser.error("--observe-deck-velocity s'utilise à l'entraînement PPO en phase 1 ou 2.")
    if args.moving_deck_practice and (args.phase != 1 or args.model):
        parser.error("--moving-deck-practice s'utilise uniquement à l'entraînement en phase 1.")
    if args.moving_deck_practice_share is not None and (
        not args.moving_deck_practice or not 0 < args.moving_deck_practice_share <= 1
    ):
        parser.error("--moving-deck-practice-share exige --moving-deck-practice et une part dans ]0, 1].")
    if args.algo in CONTRIB_ALGORITHMS:
        try:
            get_algorithm(args.algo)
        except ModuleNotFoundError as error:
            if error.name != "sb3_contrib":
                raise
            parser.error(f"{args.algo.upper()} nécessite le paquet optionnel sb3-contrib. Voir le README.")
    if args.init_from_ppo and (args.algo != "trpo" or args.resume or args.model):
        parser.error("--init-from-ppo initialise un entraînement TRPO et s'utilise seul.")
    if args.promotion_streak < 1:
        parser.error("--promotion-streak doit être positif.")
    if args.full_check_interval < 1:
        parser.error("--full-check-interval doit être positif.")
    if args.min_full_score is not None and (
        not (args.high_starts or args.cone_guidance) or not 1 <= args.min_full_score <= 20
    ):
        parser.error("--min-full-score exige des contrôles complets et un score entre 1 et 20.")
    if args.full_recoveries < 0 or (
        args.full_recoveries
        and (args.algo not in ("sac", "td3", "tqc") or not args.resume or args.min_full_score is None)
    ):
        parser.error("--full-recoveries exige une reprise SAC, TD3 ou TQC avec --min-full-score.")
    if args.learning_rate is not None and (
        args.model or not isfinite(args.learning_rate) or args.learning_rate <= 0
    ):
        parser.error("--learning-rate doit être positif et s'utilise à l'entraînement.")
    if args.gamma is not None and (args.model or args.algo not in ("ppo", "trpo") or not 0 < args.gamma <= 1):
        parser.error("--gamma doit être dans ]0, 1] et exige un entraînement PPO ou TRPO.")
    if args.sac_auto_alpha is not None and (
        args.algo != "sac" or args.model or not isfinite(args.sac_auto_alpha) or args.sac_auto_alpha <= 0
    ):
        parser.error("--sac-auto-alpha exige un entraînement SAC et une valeur initiale positive.")
    if args.sac_policy_warmup and (args.algo != "sac" or not args.resume or args.model):
        parser.error("--sac-policy-warmup exige une reprise SAC avec --resume.")
    if args.sac_reward_steps is not None and (
        args.algo != "sac" or not args.resume or args.model or args.sac_reward_steps < 1
    ):
        parser.error("--sac-reward-steps exige une reprise SAC avec --resume et un nombre positif.")
    if args.td3_reward_steps is not None and (
        args.algo != "td3" or not args.resume or args.model or args.td3_reward_steps < 1
    ):
        parser.error("--td3-reward-steps exige une reprise TD3 avec --resume et un nombre positif.")
    if args.td3_policy_warmup and (args.algo != "td3" or not args.resume or args.model):
        parser.error("--td3-policy-warmup exige une reprise TD3 avec --resume.")
    if args.td3_exploration_noise is not None and (
        args.algo != "td3" or not args.resume or args.model or not 0 < args.td3_exploration_noise <= 1
    ):
        parser.error(
            "--td3-exploration-noise exige une reprise TD3 et un écart-type entre 0 exclu et 1 inclus."
        )
    if args.sac_actor_lr is not None and (
        args.algo != "sac"
        or not args.resume
        or args.model
        or not isfinite(args.sac_actor_lr)
        or args.sac_actor_lr <= 0
    ):
        parser.error("--sac-actor-lr exige une reprise SAC avec --resume et un taux positif.")
    if args.td3_actor_lr is not None and (
        args.algo != "td3"
        or not args.resume
        or args.model
        or not isfinite(args.td3_actor_lr)
        or args.td3_actor_lr <= 0
    ):
        parser.error("--td3-actor-lr exige une reprise TD3 avec --resume et un taux positif.")
    if args.high_starts and (not args.braking or args.model):
        parser.error("--high-starts exige un entraînement avec --braking.")
    levels = BRAKING_LEVELS if args.braking else APPROACH_LEVELS if args.approach else LEVELS
    if args.reference:
        levels = REFERENCE_LEVELS
    if args.cone_guidance:
        levels = CONE_LEVELS
    if not 0 <= args.level < len(levels):
        parser.error(f"--level doit être entre 0 et {len(levels) - 1} pour ce curriculum.")
    torch.set_num_threads(1)
    if args.model:
        if args.resume:
            parser.error("--model sert à évaluer ; --resume sert à entraîner.")
        if args.continuous:
            parser.error("--continuous s'utilise pendant l'entraînement.")
        if args.bridge and (args.development or args.official or args.level == 0):
            parser.error("--bridge exige un --level supérieur à 0 hors des lots complets.")
        model = get_algorithm(args.algo).load(args.model, device="cpu")
        level = args.level
        seeds = CURRICULUM_SEEDS
        if args.development or args.official:
            level = len(levels) - 1
            seeds = OFFICIAL_SEEDS if args.official else PHASES[args.phase].development_seeds
        report = evaluate_model(
            model,
            level,
            seeds,
            phase=args.phase,
            contact_focus=args.contact_focus or args.approach or args.braking,
            brake_focus=args.brake_focus,
            attitude_focus=args.attitude_focus,
            finish_focus=args.finish_focus,
            settle_focus=args.settle_focus,
            touchdown_focus=args.touchdown_focus,
            impact_focus=args.impact_focus,
            approach=args.approach,
            braking=args.braking,
            reference=args.reference,
            cone_guidance=args.cone_guidance,
            blend=0.5 if args.bridge else 1.0,
        )
        report["phase"] = args.phase
        report["evaluated_steps"] = model.num_timesteps
        text = json.dumps(report, indent=2) + "\n"
        if args.out:
            args.out.write_text(text, encoding="utf-8")
        print(json.dumps({key: value for key, value in report.items() if key != "episodes"}, indent=2))
    else:
        if args.development or args.official:
            parser.error("--development et --official exigent --model.")
        if args.out is None or not 0 <= args.seed < 1000:
            parser.error("L'entraînement exige --out et une graine entre 0 et 999.")
        if args.steps is None and not (args.continuous or args.night_hours):
            args.steps = 131072
        if args.block <= 0 or args.block % 1024:
            parser.error("--block doit être un multiple positif de 1024.")
        if args.steps is not None and (args.steps <= 0 or args.steps % 1024):
            parser.error("--steps doit être un multiple positif de 1024.")
        try:
            if args.night_hours:
                _train_night(args)
            else:
                train(args)
        except KeyboardInterrupt:
            latest = args.out / "latest.zip"
            if latest.is_file():
                print(f"Entraînement arrêté. Dernier bloc sauvegardé : {latest}", flush=True)
            else:
                print("Entraînement arrêté avant la sauvegarde du premier bloc.", flush=True)


if __name__ == "__main__":
    main()

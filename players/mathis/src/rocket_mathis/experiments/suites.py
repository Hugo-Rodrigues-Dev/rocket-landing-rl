"""Les suites d'expériences : quelles configurations, sur quelles graines, avec quel budget.

Une suite est une liste de Config ; chaque Config est répétée sur ses graines. Ajouter une
expérience revient à ajouter une entrée à SUITES.
"""

from dataclasses import dataclass
from pathlib import Path

SEEDS = (0, 1, 2)


@dataclass(frozen=True)
class Config:
    """Une configuration d'entraînement, répétée sur plusieurs graines."""

    name: str
    algo: str
    arch: str
    steps: int
    args: tuple[str, ...] = ()  # options supplémentaires de train.py (--set …, --no-curriculum)
    seeds: tuple[int, ...] = SEEDS
    phase: int = 0


PPO_STEPS = 1_500_000
PHASE2_MODEL = Path(__file__).resolve().parents[3] / "models" / "ppo-grouped-phase2.zip"
OFF_POLICY_STEPS = 1_000_000
SEEDS4 = (0, 1, 2, 3)
# Un seul allumage, bonus d'efficacité si posée, bonus de toucher doux (étapes 14 et 15)
TOUCH = ("single_burn=true", "reward.w_quick=10", "reward.w_settle=10", "reward.w_touch=30")
# Candidats de la finale (étape 16) : observation et exploration, dans la configuration de
# « vent/calme ». v1 : l'ancienne observation, résultats de « vent/calme » ; v2 : la nouvelle seule ;
# v2-sde : exploration gSDE (bruit lissé, models.SDE) ; v2-poussee : bruit réduit sur la seule poussée
# (écart-type 0,2 au lieu de 0,6) : un allumage bruité au mauvais moment est irréversible.
CANDIDATES = {
    "v2": (),
    "v2-sde": ("--sde",),
    "v2-poussee": ("--throttle-log-std", "-1.6"),
    "v1": (),
}
FINAL_STEPS = 6_000_000  # deux fois plus long : plusieurs graines progressaient encore à 3 M de pas

SUITES: dict[str, list[Config]] = {
    # Le résultat principal, sur plusieurs graines : notre réseau contre celui de SB3.
    "principal": [
        Config("ppo-grouped", "ppo", "grouped", PPO_STEPS),
        Config("ppo-mlp", "ppo", "mlp", PPO_STEPS),
    ],
    # Ablations de l'étape 6 : on retire un seul changement à la fois (réseau grouped).
    "ablations": [
        Config("sans-cap", "ppo", "grouped", PPO_STEPS, ("--set", "heading_frame=false")),
        Config("sans-cone", "ppo", "grouped", PPO_STEPS, ("--set", "guidance.cone_slope=0")),
        Config("sans-curriculum", "ppo", "grouped", PPO_STEPS, ("--no-curriculum",)),
    ],
    # Les autres algorithmes sur la nouvelle base (GPU utilisé s'il y en a un).
    "algos": [
        Config("sac-grouped", "sac", "grouped", OFF_POLICY_STEPS, seeds=(0, 1)),
        Config("sac-mlp", "sac", "mlp", OFF_POLICY_STEPS, seeds=(0, 1)),
        Config("td3-grouped", "td3", "grouped", OFF_POLICY_STEPS, seeds=(0, 1)),
    ],
    # Phase 2 (RCS, 50 kg) : poids du coût du carburant brûlé (w_fuel, par kg). 0 = sans coût, PPO
    # pulsait ; on cherche le poids qui pousse vers un seul allumage sans faire peur d'allumer.
    "phase2": [
        Config(
            f"carburant-{w:g}", "ppo", "grouped", 3_000_000, ("--set", f"reward.w_fuel={w}"), (0,), phase=2
        )
        for w in (0.0, 0.5, 1.0, 2.0)
    ],
    # Le meilleur poids de « phase2 » (1/kg, la valeur par défaut) sur quatre graines : les 96 %
    # d'une seule graine tiennent-ils ? Relancé aussi sur la graine 0 avec la simulation de l'étape 8.
    "phase2-graines": [Config("carburant-1", "ppo", "grouped", 3_000_000, seeds=(0, 1, 2, 3), phase=2)],
    # Phase 3 (vagues) : PPO de bout en bout, réglages de la phase 2 inchangés, vagues du contrat
    # dès le départ facile. Mesure de départ (lancée avant wave_curriculum, qui vaut True par défaut).
    "phase3": [
        Config(
            "base", "ppo", "grouped", 3_000_000, ("--set", "waves.curriculum=false"), (0, 1, 2, 3), phase=3
        )
    ],
    # Phase 3 : les vagues grandissent avec le curriculum (0 au départ facile → contrat).
    "phase3-vagues": [Config("vagues", "ppo", "grouped", 3_000_000, seeds=(0, 1, 2, 3), phase=3)],
    # Phase 3 : repartir du modèle de phase 2 (71 % sans réentraînement), entrées du pont à 0.
    "phase3-transfert": [
        Config(
            "depuis-phase2", "ppo", "grouped", 3_000_000, ("--init", str(PHASE2_MODEL)), (0, 1, 2, 3), phase=3
        )
    ],
    # Idem, curriculum au niveau 1 dès le départ : le modèle repris ne repasse pas par les seuls
    # départs faciles (oubli catastrophique de la campagne précédente).
    "phase3-transfert-n1": [
        Config(
            "depuis-phase2-niveau1",
            "ppo",
            "grouped",
            3_000_000,
            ("--init", str(PHASE2_MODEL), "--curriculum-start", "1"),
            (0, 1, 2, 3),
            phase=3,
        )
    ],
    # Idem, critique échauffé 300 000 pas la politique figée, puis taux d'apprentissage divisé par 3 :
    # réentraîner faisait perdre ce que le modèle savait (71 % → ~40 %).
    "phase3-transfert-critique": [
        Config(
            "critique-echauffe",
            "ppo",
            "grouped",
            3_000_000,
            (
                "--init",
                str(PHASE2_MODEL),
                "--curriculum-start",
                "1",
                "--critic-warmup",
                "300000",
                "--lr",
                "1e-4",
            ),
            (0, 1, 2, 3),
            phase=3,
        )
    ],
    # Jump start (jumpstart.py) : PPO depuis zéro, le PD pilote le début des épisodes d'entraînement,
    # sa part diminue jusqu'à 0. Départs et vagues du contrat dès le début.
    "phase3-jumpstart": [
        Config("jumpstart", "ppo", "grouped", 3_000_000, ("--jump-start",), (0, 1, 2, 3), phase=3)
    ],
    # Jump start depuis le modèle de phase 2 (71 % sans réentraînement), passation au plus bas à 10 m :
    # reprendre la main à 3 m, en plein freinage du PD, était peut-être plus dur qu'un vol entier.
    "phase3-jumpstart-transfert": [
        Config(
            "jumpstart-phase2",
            "ppo",
            "grouped",
            3_000_000,
            ("--jump-start", "--handover-floor", "10", "--init", str(PHASE2_MODEL)),
            (0, 1, 2, 3),
            phase=3,
        )
    ],
    # Campagne combinée : le jump start depuis zéro (51 %, sans oubli à gérer), plus les trois idées
    # tirées du diagnostic du PD et des essais de Quentin : récompense de contact (sous 5 m, aligné
    # sur le pont, sans glisser, bonus au toucher), moins de bruit d'exploration (surtout la poussée,
    # qui clignotait), meilleur modèle choisi au nombre de poses (par défaut depuis cette campagne).
    # Phase 3 dans les conditions de l'étape 11 (bascule ±2,1°, jambes amorties) : la meilleure méthode
    # (jump start depuis zéro), les autres réglages par défaut. À comparer aux 91 % du modèle de phase 2.
    "phase3-jambes": [
        Config("jumpstart", "ppo", "grouped", 3_000_000, ("--jump-start",), (0, 1, 2, 3), phase=3)
    ],
    # Conditions de l'étape 11 (bascule ±2,1°, jambes amorties), sur 4 graines :
    # - la phase 2 telle qu'elle a été validée (1/kg), pour savoir si 85 % tient sur toutes les graines ;
    # - la phase 3 par transfert depuis le modèle de phase 2 (91 % sans réentraînement) : critique
    #   échauffé, taux d'apprentissage réduit, curriculum au niveau 1. Améliore-t-on, ou oublie-t-on ?
    "jambes": [
        Config("phase2", "ppo", "grouped", 3_000_000, seeds=(0, 1, 2, 3), phase=2),
        Config(
            "phase3-transfert",
            "ppo",
            "grouped",
            3_000_000,
            (
                "--init",
                str(PHASE2_MODEL),
                "--curriculum-start",
                "1",
                "--critic-warmup",
                "300000",
                "--lr",
                "1e-4",
            ),
            (0, 1, 2, 3),
            phase=3,
        ),
    ],
    # Phase 2 depuis zéro, 4 graines : un seul changement architectural ou conceptuel par config,
    # à comparer au réglage actuel (campagne « jambes », config phase2).
    "concepts": [
        Config(
            "obs-freinage",
            "ppo",
            "grouped",
            3_000_000,
            ("--set", "observation=v1-freinage"),
            (0, 1, 2, 3),
            phase=2,
        ),
        Config(
            "hysteresis",
            "ppo",
            "grouped",
            3_000_000,
            ("--set", "engine_hysteresis=0.2"),
            (0, 1, 2, 3),
            phase=2,
        ),
        Config("critique-separe", "ppo", "grouped-separe", 3_000_000, seeds=(0, 1, 2, 3), phase=2),
        Config("reseau-large", "ppo", "grouped-large", 3_000_000, seeds=(0, 1, 2, 3), phase=2),
        Config(
            "retours-normalises", "ppo", "grouped", 3_000_000, ("--normalize-reward",), (0, 1, 2, 3), phase=2
        ),
    ],
    # Les trois gagnants de « concepts » ensemble (critique séparé, réseau large, retours normalisés),
    # phase 2 depuis zéro sur 4 graines. « concepts » a été arrêtée à 12 runs sur 20 : chaque gagnant
    # avait déjà 97 à 100 % sur 2 graines, contre 90 % ± 4 % sans option.
    "combinee": [
        Config(
            "large-separe-normalise",
            "ppo",
            "grouped-large-separe",
            3_000_000,
            ("--normalize-reward",),
            (0, 1, 2, 3),
            phase=2,
        )
    ],
    # Ablation de « combinee » : on retire un seul des trois gagnants à la fois. Le contrat de phase 2
    # plafonne (98-100 %) : comparer aussi les pas pour l'atteindre, la précision et la phase 3.
    # « separe-normalise » dit si le réseau large (1,4 fois plus lent) sert encore.
    "ablation-combinee": [
        Config(
            "separe-normalise",
            "ppo",
            "grouped-separe",
            3_000_000,
            ("--normalize-reward",),
            (0, 1, 2, 3),
            phase=2,
        ),
        Config(
            "large-normalise",
            "ppo",
            "grouped-large",
            3_000_000,
            ("--normalize-reward",),
            (0, 1, 2, 3),
            phase=2,
        ),
        Config("large-separe", "ppo", "grouped-large-separe", 3_000_000, seeds=(0, 1, 2, 3), phase=2),
    ],
    # Un seul allumage, comme un Falcon 9 (single_burn : allumé, le moteur ne coupe plus avant le
    # contact), réseau et retours de l'étape 13. Phase 2 depuis zéro, puis évaluée en phase 3 :
    # - la contrainte seule ;
    # - avec les bonus d'efficacité versés si posée : vol court, stabilisation rapide (+10 chacun).
    "un-allumage": [
        Config(
            "contrainte",
            "ppo",
            "grouped-separe",
            3_000_000,
            ("--normalize-reward", "--set", "single_burn=true"),
            (0, 1, 2, 3),
            phase=2,
        ),
        Config(
            "contrainte-bonus",
            "ppo",
            "grouped-separe",
            3_000_000,
            ("--normalize-reward", "--set", "single_burn=true", "reward.w_quick=10", "reward.w_settle=10"),
            (0, 1, 2, 3),
            phase=2,
        ),
    ],
    # Étape 15 : un seul allumage, bonus d'efficacité et toucher doux (w_touch=30 : la qualité du
    # premier contact, nulle à 2 m/s). « un-allumage » touchait à 1,6 m/s.
    # - calme : phase 2, évaluée ensuite en phases 3 et 4 ;
    # - calme-profil : idem, guidage d'un suicide burn (freinage visé de 5 m/s², la décélération
    #   d'un allumage à 80 %, au lieu de 2,5 m/s² ; plus de plafond à 15 m/s) : Φ ne pousse plus à
    #   freiner tôt, il laisse tomber puis freine fort ;
    # - vent : la même chose entraînée en phase 4 (vagues et vent).
    "vent": [
        Config(
            name,
            "ppo",
            "grouped-separe",
            3_000_000,
            ("--normalize-reward", "--set", *TOUCH, *extra),
            SEEDS4,
            phase=phase,
        )
        for name, extra, phase in (
            ("calme", (), 2),
            ("calme-profil", ("guidance.braking_accel=5", "guidance.descent_max=45"), 2),
            ("vent", (), 4),
        )
    ],
    # Étape 16 : l'observation v2 dans la configuration de « vent/calme » (92 % ± 4 % avec la v1),
    # et deux façons d'explorer avec elle (CANDIDATES).
    "observation": [
        Config(
            name,
            "ppo",
            "grouped-separe",
            3_000_000,
            ("--normalize-reward", *extra, "--set", *TOUCH),
            SEEDS4,
            phase=2,
        )
        for name, extra in CANDIDATES.items()
        if name != "v1"
    ],
    "phase3-combine": [
        Config(
            "contact-bruit",
            "ppo",
            "grouped",
            3_000_000,
            (
                "--jump-start",
                "--handover-floor",
                "10",
                "--log-std",
                "-1.0",
                "--throttle-log-std",
                "-1.6",
                "--set",
                "reward.w_deck_tilt=20",
                "reward.w_deck_omega=5",
                "reward.w_drift=2",
                "reward.w_touch=15",
            ),
            (0, 1, 2, 3),
            phase=3,
        )
    ],
}
SUITES["nuit"] = SUITES["principal"] + SUITES["ablations"] + SUITES["algos"]

# Dernière campagne (étape 17) : ce que les campagnes ont retenu, ensemble. Observation v1 (92 %
# contre 68 % pour la v2), bruit réduit sur la poussée (+ 11 points avec la v2), 3 M de pas (6 M
# n'ont rien changé en moyenne), 8 graines : le gain vient surtout de la meilleure graine, que la
# sélection sur 500 vols jamais vus retrouve (selection.py model derniere).
SUITES["derniere"] = [
    Config(
        "v1-poussee",
        "ppo",
        "grouped-separe",
        3_000_000,
        ("--normalize-reward", *CANDIDATES["v2-poussee"], "--set", *TOUCH, "observation=v1"),
        tuple(range(8)),
        phase=2,
    )
]

# Finales : le candidat choisi (selection.py config) entraîné 6 M de pas en phase 2 (un seul allumage,
# rejoué ensuite en phases 3 et 4), plus un modèle de phase 0 (rejoué en phase 1) dans la même
# observation. Le modèle final est choisi sur 500 vols jamais vus (selection.py model).
for _name, _extra in CANDIDATES.items():
    _obs = ("observation=v1",) if _name == "v1" else ()
    SUITES[f"finale-{_name}"] = [
        Config(
            "phase2",
            "ppo",
            "grouped-separe",
            FINAL_STEPS,
            ("--normalize-reward", *_extra, "--set", *TOUCH, *_obs),
            SEEDS4,
            phase=2,
        ),
        Config(
            "phase0",
            "ppo",
            "grouped-separe",
            1_500_000,
            ("--normalize-reward", *_extra, *(("--set", *_obs) if _obs else ())),
            (0, 1),
            phase=0,
        ),
    ]

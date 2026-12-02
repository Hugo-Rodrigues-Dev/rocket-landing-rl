"""Campagnes d'expériences : plusieurs graines, ablations et algorithmes, en une commande.

    uv run python -m rocket_mathis.campaign nuit --jobs 3            # lance (ou reprend) la campagne
    uv run python -m rocket_mathis.campaign nuit --dry-run           # affiche les runs sans les lancer
    uv run python -m rocket_mathis.campaign nuit --summary           # tableau des résultats
    uv run python -m rocket_mathis.campaign principal --seeds 0 --steps-scale 0.01   # essai rapide
    uv run python -m rocket_mathis.campaign phase2 --jobs 4 --n-envs 8   # coût du carburant, phase 2
    uv run python -m rocket_mathis.campaign phase2-graines --jobs 4 --n-envs 8   # 1/kg sur 4 graines
    uv run python -m rocket_mathis.campaign phase3 --jobs 4 --n-envs 8   # vagues, 4 graines
    uv run python -m rocket_mathis.campaign phase3-vagues --jobs 4 --n-envs 8   # + curriculum sur les vagues
    uv run python -m rocket_mathis.campaign phase3-transfert --jobs 4 --n-envs 8   # depuis la phase 2
    uv run python -m rocket_mathis.campaign phase3-transfert-n1 --jobs 4 --n-envs 8   # + niveau 1
    uv run python -m rocket_mathis.campaign phase3-transfert-critique --jobs 4 --n-envs 8   # + critique
    uv run python -m rocket_mathis.campaign phase3-jumpstart --jobs 4 --n-envs 8   # le PD guide le début
    uv run python -m rocket_mathis.campaign phase3-jumpstart-transfert --jobs 4 --n-envs 8   # + phase 2
    uv run python -m rocket_mathis.campaign phase3-combine --jobs 4 --n-envs 8   # contact, bruit, sélection
    uv run python -m rocket_mathis.campaign phase3-jambes --jobs 4 --n-envs 8   # ±2,1°, jambes amorties

Chaque run est un `rocket_mathis.train` dans son propre processus, nommé <suite>-<config>-s<graine>.
Un run terminé (evaluation.json présent) est sauté : relancer la commande reprend là où elle
s'est arrêtée. Après l'entraînement en phase 0, le meilleur modèle est aussi évalué en phase 1
(barge mobile). Pendant la campagne, l'ordinateur ne se met pas en veille (sans changer ses réglages).

Sorties dans runs/ (ignoré par git) : un dossier par run, les journaux dans runs/campagnes/<suite>/,
et le résumé (moyenne ± écart-type sur les graines) dans runs/campagnes/<suite>/resume.md et .csv.

Les runs parallèles écrivent dans MLflow par un serveur local que la campagne démarre elle-même
(SQLite ne supporte pas bien plusieurs écrivains), sauf si MLFLOW_TRACKING_URI pointe déjà vers
un serveur (DagsHub, voir common/README.md).
"""

import argparse
import contextlib
import csv
import json
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

RUNS_DIR = Path.cwd() / "runs"
SEEDS = (0, 1, 2)
# Sous-processus en UTF-8 : sous Windows, une sortie redirigée vers un fichier serait en cp1252
# et les « é » ou « → » de train.py feraient planter le run.
CHILD_ENV = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}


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


@dataclass(frozen=True)
class Run:
    suite: str
    config: Config
    seed: int
    steps: int

    @property
    def name(self) -> str:
        return f"{self.suite}-{self.config.name}-s{self.seed}"

    @property
    def run_dir(self) -> Path:
        return RUNS_DIR / self.name

    def command(self, n_envs: int) -> list[str]:
        c = self.config
        cmd = [sys.executable, "-m", "rocket_mathis.train", "--algo", c.algo, "--arch", c.arch]
        cmd += ["--steps", str(self.steps), "--seed", str(self.seed), "--name", self.name]
        cmd += ["--phase", str(c.phase)]
        if c.algo == "ppo":
            cmd += ["--n-envs", str(n_envs)]
        return cmd + list(c.args)


PPO_STEPS = 1_500_000
PHASE2_MODEL = Path(__file__).resolve().parents[2] / "models" / "ppo-grouped-phase2.zip"
OFF_POLICY_STEPS = 1_000_000

SUITES: dict[str, list[Config]] = {
    # Le résultat principal, sur plusieurs graines : notre réseau contre celui de SB3.
    "principal": [
        Config("ppo-grouped", "ppo", "grouped", PPO_STEPS),
        Config("ppo-mlp", "ppo", "mlp", PPO_STEPS),
    ],
    # Ablations de l'étape 6 : on retire un seul changement à la fois (réseau grouped).
    "ablations": [
        Config("sans-cap", "ppo", "grouped", PPO_STEPS, ("--set", "heading_frame=false")),
        Config("sans-cone", "ppo", "grouped", PPO_STEPS, ("--set", "ref_cone_slope=0")),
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
        Config(f"carburant-{w:g}", "ppo", "grouped", 3_000_000, ("--set", f"w_fuel={w}"), (0,), phase=2)
        for w in (0.0, 0.5, 1.0, 2.0)
    ],
    # Le meilleur poids de « phase2 » (1/kg, la valeur par défaut) sur quatre graines : les 96 %
    # d'une seule graine tiennent-ils ? Relancé aussi sur la graine 0 avec la simulation de l'étape 8.
    "phase2-graines": [Config("carburant-1", "ppo", "grouped", 3_000_000, seeds=(0, 1, 2, 3), phase=2)],
    # Phase 3 (vagues) : PPO de bout en bout, réglages de la phase 2 inchangés, vagues du contrat
    # dès le départ facile. Mesure de départ (lancée avant wave_curriculum, qui vaut True par défaut).
    "phase3": [
        Config("base", "ppo", "grouped", 3_000_000, ("--set", "wave_curriculum=false"), (0, 1, 2, 3), phase=3)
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
                "w_deck_tilt=20",
                "w_deck_omega=5",
                "w_drift=2",
                "w_touch=15",
            ),
            (0, 1, 2, 3),
            phase=3,
        )
    ],
}
SUITES["nuit"] = SUITES["principal"] + SUITES["ablations"] + SUITES["algos"]


def label(suite: str, steps_scale: float) -> str:
    """Nom des runs : un essai raccourci ne doit jamais passer pour un run complet déjà fait."""
    return suite if steps_scale == 1 else f"{suite}-essai{steps_scale:g}"


def plan(suite: str, seeds: list[int] | None, steps_scale: float) -> list[Run]:
    """Runs de la suite, dans l'ordre (les plus importants d'abord), graines entrelacées."""
    configs, name = SUITES[suite], label(suite, steps_scale)
    max_seeds = max(len(c.seeds) for c in configs)
    runs = []
    for i in range(max_seeds):  # graine 0 de toutes les configs, puis graine 1… : résultats utiles tôt
        for c in configs:
            if i < len(c.seeds) and (seeds is None or c.seeds[i] in seeds):
                runs.append(Run(name, c, c.seeds[i], max(2048, int(c.steps * steps_scale))))
    return runs


# ---------------------------------------------------------------------------- serveur MLflow


class MlflowServer:
    """Serveur MLflow local devant la base SQLite, le temps de la campagne."""

    def __init__(self, port: int = 5000):
        self.port, self.process = port, None

    def __enter__(self):
        if os.environ.get("MLFLOW_TRACKING_URI"):
            print(f"MLflow : serveur existant {os.environ['MLFLOW_TRACKING_URI'].split('@')[-1]}")
            return self
        RUNS_DIR.mkdir(exist_ok=True)
        env = {**CHILD_ENV, "MLFLOW_DISABLE_TELEMETRY": "true", "DO_NOT_TRACK": "true"}
        cmd = [sys.executable, "-m", "mlflow", "server", "--port", str(self.port)]
        cmd += ["--backend-store-uri", f"sqlite:///{RUNS_DIR / 'mlflow.db'}"]
        cmd += ["--artifacts-destination", str(RUNS_DIR / "mlflow-artifacts")]
        self.log = open(RUNS_DIR / "mlflow-server.log", "a", encoding="utf-8")
        self.process = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT, env=env)
        url = f"http://127.0.0.1:{self.port}"
        for _ in range(60):
            try:
                urllib.request.urlopen(f"{url}/health", timeout=1)
                break
            except OSError:
                time.sleep(1)
        else:
            raise RuntimeError(f"le serveur MLflow ne répond pas, voir {RUNS_DIR / 'mlflow-server.log'}")
        os.environ["MLFLOW_TRACKING_URI"] = CHILD_ENV["MLFLOW_TRACKING_URI"] = url
        print(f"MLflow : serveur local {url} (interface ouverte pendant la campagne)")
        return self

    def __exit__(self, *exc):
        if self.process:
            if sys.platform == "win32":  # mlflow server lance des processus uvicorn : tout l'arbre
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(self.process.pid)], capture_output=True)
            self.process.terminate()
            self.process.wait(timeout=30)
            self.log.close()
            os.environ.pop("MLFLOW_TRACKING_URI", None)
            CHILD_ENV.pop("MLFLOW_TRACKING_URI", None)


# ---------------------------------------------------------------------------- veille


@contextlib.contextmanager
def keep_awake():
    """Empêche la mise en veille tant que la campagne tourne ; rien n'est changé dans les réglages.
    Windows : SetThreadExecutionState ; macOS : caffeinate ; ailleurs : rien."""
    if sys.platform == "win32":
        import ctypes

        es_continuous, es_system_required = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(es_continuous | es_system_required)
        try:
            yield
        finally:
            ctypes.windll.kernel32.SetThreadExecutionState(es_continuous)
    elif sys.platform == "darwin":
        caffeinate = subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
        try:
            yield
        finally:
            caffeinate.terminate()
    else:
        yield


# ---------------------------------------------------------------------------- exécution


def run_one(run: Run, n_envs: int, log_dir: Path) -> str:
    """Entraîne, puis évalue en phase 1. Renvoie l'état : fait, sauté, échec."""
    if (run.run_dir / "evaluation.json").exists():
        return "sauté (déjà fait)"
    log = log_dir / f"{run.name}.log"
    start = time.time()
    with open(log, "w", encoding="utf-8") as out:
        code = subprocess.call(run.command(n_envs), stdout=out, stderr=subprocess.STDOUT, env=CHILD_ENV)
    if code != 0:
        return f"échec (code {code}, voir {log})"
    model = run.run_dir / "best_model.zip"  # comme train.py : le meilleur, sinon le dernier
    if not model.exists():
        model = run.run_dir / "final.zip"
    if model.exists() and run.config.phase == 0:
        evaluation = subprocess.run(
            [sys.executable, "-m", "rocket_mathis.evaluate", str(model), "--phase", "1"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=CHILD_ENV,
        )
        json_start = evaluation.stdout.find("{")
        if evaluation.returncode == 0 and json_start >= 0:
            path = run.run_dir / "evaluation-phase1.json"
            path.write_text(evaluation.stdout[json_start:], encoding="utf-8")
    return f"fait en {(time.time() - start) / 60:.0f} min"


def launch(runs: list[Run], jobs: int, n_envs: int, log_dir: Path) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(runs)} runs, {jobs} en parallèle, PPO sur {n_envs} environnements")
    with keep_awake(), MlflowServer(), ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = {pool.submit(run_one, run, n_envs, log_dir): run for run in runs}
        for i, future in enumerate(as_completed(futures), 1):
            print(f"[{i}/{len(runs)}] {futures[future].name} : {future.result()}", flush=True)


# ---------------------------------------------------------------------------- résumé


@dataclass
class Result:
    config: str
    seeds: list[int] = field(default_factory=list)
    values: dict[str, list[float]] = field(default_factory=dict)

    def add(self, key: str, value) -> None:
        if value is not None:
            self.values.setdefault(key, []).append(float(value))


COLUMNS = {  # clé → (titre, format)
    "contract": ("Contrat", "{:.0%}"),
    "precision": ("Précision (m)", "{:.2f}"),
    "impact": ("Vitesse au contact (m/s)", "{:.2f}"),
    "ignitions": ("Allumages", "{:.1f}"),
    "fuel": ("Carburant restant (kg)", "{:.1f}"),
    "phase1": ("Phase 1", "{:.0%}"),
    "steps_to_contract": ("Pas pour atteindre le contrat", "{:,.0f}"),
    "minutes": ("Durée (min)", "{:.0f}"),
}


def _read(log: Path) -> str:
    return log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""


def steps_to_contract(log: Path) -> float | None:
    """Pas d'entraînement au passage à la difficulté 1 (curriculum), d'après le journal."""
    match = re.search(r"difficulté → 1\.0 \(pas ([\d,\s ]+)\)", _read(log))
    return float(re.sub(r"\D", "", match.group(1))) if match else None


def summarize(suite: str, runs: list[Run], log_dir: Path) -> str:
    results: dict[str, Result] = {}
    for run in runs:
        evaluation = run.run_dir / "evaluation.json"
        if not evaluation.exists():
            continue
        r = results.setdefault(run.config.name, Result(run.config.name))
        r.seeds.append(run.seed)
        e0 = json.loads(evaluation.read_text(encoding="utf-8"))
        r.add("contract", e0["success_rate"])
        r.add("precision", e0["precision_median_m"])
        r.add("impact", e0["impact_speed_mean"])
        r.add("ignitions", e0.get("ignitions_mean"))
        r.add("fuel", e0.get("fuel_remaining_mean_kg"))
        phase1 = run.run_dir / "evaluation-phase1.json"
        if phase1.exists():
            r.add("phase1", json.loads(phase1.read_text(encoding="utf-8"))["success_rate"])
        r.add("steps_to_contract", steps_to_contract(log_dir / f"{run.name}.log"))
        minutes = re.search(r"terminé en ([\d.]+) min", _read(log_dir / f"{run.name}.log"))
        r.add("minutes", minutes.group(1) if minutes else None)

    def cell(r: Result, key: str) -> str:
        values = r.values.get(key, [])
        if not values:
            return "—"
        fmt = COLUMNS[key][1]
        text = fmt.format(statistics.mean(values)).replace(",", " ")
        if len(values) > 1:
            text += " ± " + fmt.format(statistics.stdev(values)).replace(",", " ")
        return text if len(values) == len(r.seeds) else f"{text} ({len(values)}/{len(r.seeds)})"

    header = ["Configuration", "Graines", *(title for title, _ in COLUMNS.values())]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    rows = []
    for r in results.values():
        cells = [cell(r, key) for key in COLUMNS]
        lines.append(f"| {r.config} | {len(r.seeds)} | " + " | ".join(cells) + " |")
        rows.append([r.config, len(r.seeds), *cells])
    table = "\n".join(lines)
    with open(log_dir / "resume.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([header, *rows])
    note = "Moyenne ± écart-type sur les graines ; (k/n) : valeur disponible pour k graines sur n.\n"
    (log_dir / "resume.md").write_text(f"# Campagne {suite}\n\n{table}\n\n{note}", encoding="utf-8")
    return table


def main():
    parser = argparse.ArgumentParser(description="Campagnes d'expériences")
    parser.add_argument("suite", choices=list(SUITES))
    parser.add_argument(
        "--jobs", type=int, default=max(1, (os.cpu_count() or 4) // 5), help="runs en parallèle"
    )
    parser.add_argument("--n-envs", type=int, default=4, help="environnements par run PPO")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="restreindre les graines")
    parser.add_argument("--steps-scale", type=float, default=1.0, help="multiplie les pas (essais rapides)")
    parser.add_argument("--dry-run", action="store_true", help="afficher les runs sans les lancer")
    parser.add_argument("--summary", action="store_true", help="seulement le tableau des résultats")
    args = parser.parse_args()

    runs = plan(args.suite, args.seeds, args.steps_scale)
    log_dir = RUNS_DIR / "campagnes" / label(args.suite, args.steps_scale)
    if args.dry_run:
        for run in runs:
            state = "fait" if (run.run_dir / "evaluation.json").exists() else "à faire"
            print(f"{run.name:40s} {state:8s} {' '.join(run.command(args.n_envs)[2:])}")
        return
    if not args.summary:
        launch(runs, args.jobs, args.n_envs, log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    print(summarize(args.suite, runs, log_dir))
    print(f"\nRésumé : {log_dir / 'resume.md'}")


if __name__ == "__main__":
    main()

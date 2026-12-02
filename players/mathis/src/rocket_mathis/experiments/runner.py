"""Lancer les runs d'une suite : un `rocket_mathis.rl.train` par processus, plusieurs en parallèle.

Un run terminé (evaluation.json présent) est sauté : relancer reprend là où on s'est arrêté.
"""

import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from rocket_mathis.experiments.suites import SUITES, Config
from rocket_mathis.experiments.system import CHILD_ENV, RUNS_DIR, MlflowServer, keep_awake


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
        cmd = [sys.executable, "-m", "rocket_mathis.rl.train", "--algo", c.algo, "--arch", c.arch]
        cmd += ["--steps", str(self.steps), "--seed", str(self.seed), "--name", self.name]
        cmd += ["--phase", str(c.phase)]
        if c.algo == "ppo":
            cmd += ["--n-envs", str(n_envs)]
        return cmd + list(c.args)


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
            [sys.executable, "-m", "rocket_mathis.evaluation.evaluate", str(model), "--phase", "1"],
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

# rocket_common

Code commun aux trois joueurs. On le modifie par une PR relue par les trois ; chacun l'utilise dans son paquet :

```bash
uv add --package rocket_<prenom> rocket_common
```

## Suivi des expériences : [`tracking.py`](src/rocket_common/tracking.py)

WandB (imposé par le sujet) et MLflow derrière la même interface. Chaque suivi reçoit les paramètres du run, tout ce que Stable-Baselines3 journalise pendant l'entraînement, les résultats finaux et les fichiers à garder.

```python
from rocket_common.tracking import RunInfo, start_trackers

info = RunInfo(name, run_dir, params={"algo": "ppo", "env": config}, group="hugo", tags=["phase0", "ppo"])
trackers = start_trackers(["wandb", "mlflow"], info, runs_dir=Path("runs"))
model.set_logger(Logger(None, [HumanOutputFormat(sys.stdout), *(t.writer() for t in trackers)]))
model.learn(...)
for t in trackers:
    t.summary({"contract/success_rate": results["success_rate"]})
    t.artifact(run_dir / "evaluation.json")
    t.finish()
```

`group` est le prénom : il range les runs de chacun dans WandB et MLflow.

- **WandB** : en ligne si `wandb login` a été fait, sinon hors ligne (`wandb sync <run_dir>/wandb/...` plus tard).
- **MLflow** : sur le serveur commun si `MLFLOW_TRACKING_URI` est défini, sinon dans une base locale `runs/mlflow.db`. La télémétrie de MLflow est coupée.

## Serveur MLflow partagé (DagsHub)

DagsHub crée gratuitement un serveur MLflow pour chaque dépôt.

1. Une personne crée un compte [DagsHub](https://dagshub.com) et connecte le dépôt GitHub `Hugo-Rodrigues-Dev/rocket-landing-rl`. Le serveur MLflow est créé avec le dépôt.
2. Elle ajoute les deux autres comme collaborateurs ; chacun a son propre compte DagsHub.
3. Chacun crée un jeton dans ses réglages DagsHub et écrit à la racine du dépôt un fichier `.env` (ignoré par git, **ne jamais le commiter**) :

   ```
   MLFLOW_TRACKING_URI=https://dagshub.com/<compte>/rocket-landing-rl.mlflow
   MLFLOW_TRACKING_USERNAME=<son nom d'utilisateur DagsHub>
   MLFLOW_TRACKING_PASSWORD=<son jeton>
   ```

4. Les runs vont alors sur le serveur commun ; l'interface est sur DagsHub, onglet *Experiments*.

Le dépôt GitHub étant public, les expériences le seront aussi.

Sans serveur, l'interface locale :

```bash
MLFLOW_DISABLE_TELEMETRY=true uv run mlflow ui --backend-store-uri sqlite:///runs/mlflow.db
```

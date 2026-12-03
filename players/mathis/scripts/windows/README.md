# Scripts Windows (PC d'entraînement)

Les campagnes tournent sur le PC Windows, joint en SSH. Les scripts sont en ASCII : PowerShell 5.1
lit les `.ps1` comme du texte ANSI. Ils trouvent le dépôt à partir de leur propre emplacement.

| Script | Rôle |
|---|---|
| `lancer.ps1 -Suite <suite>` | crée et démarre une tâche planifiée qui exécute la campagne : elle survit à la fin de la session SSH, et la campagne empêche la mise en veille |
| `lancer.ps1 -Finale` | idem pour `finale.ps1` (tâche `rocket-finale`) |
| `finale.ps1` | la chaîne de nuit de l'étape 16 : attend la fin de la campagne `observation`, choisit la configuration (`selection.py config`), lance `finale-<choix>`, puis choisit le modèle final (`selection.py model`) ; journal dans `runs\finale.log` |
| `campagne.ps1 -Suite <suite>` | la campagne elle-même (`rocket_mathis.experiments.campaign`), journal dans `runs\campagne-<suite>.log` |
| `statut.ps1 -Suite <suite>` | avancement : pas, niveau du curriculum, 3 dernières évaluations de chaque run |
| `sync.ps1 [-Exclude <préfixe>]` | envoie les runs W&B hors ligne dans le projet de l'équipe |

```powershell
powershell -ExecutionPolicy Bypass -File players\mathis\scripts\windows\lancer.ps1 -Suite phase3-jambes
powershell -ExecutionPolicy Bypass -File players\mathis\scripts\windows\statut.ps1 -Suite phase3-jambes
```

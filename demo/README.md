# Démo 3D

Rejouer les vols de l'agent entraîné dans une scène 3D soignée (Three.js), sans toucher à la physique : MuJoCo et le
modèle PPO produisent les vols, la démo ne fait que les afficher.

```
MuJoCo + modèle PPO  ──►  vols JSON (100 Hz)  ──►  Three.js : fusée et barge glTF, mer, ciel, flamme, fumée, RCS
   export/export_flights.py            web/public/flights           web/
Blender (script Python, sans interface)  ──►  web/public/models/{booster,barge}.glb + rig.json
   blender/build_models.py
```

| Dossier | Contenu |
|---|---|
| `export/` | enregistrement des vols depuis l'environnement du contrat (`rocket_mathis`) |
| `blender/` | construction des modèles 3D par script : fusée, barge, textures générées, export glTF |
| `refs/` | sources et photos de référence du modèle ([REFERENCES.md](refs/REFERENCES.md)) |
| `web/` | visualiseur Three.js ; `public/` contient les modèles et les vols prêts à l'emploi |

## Lancer la démo

```
cd demo/web && npm install && npm run dev
```

Les modèles et une sélection de vols sont déjà dans `web/public/` (phase 2 et phase 3, graines 10 000 à 10 005 du
contrat, modèle `ppo-grouped-phase2`, dont un atterrissage dur en phase 3).

## Régénérer

```
# vols (depuis la racine du dépôt)
uv run python demo/export/export_flights.py players/mathis/models/ppo-grouped-phase2.zip --phase 3 \
    --seeds 10000 10001 10002 --out demo/web/public/flights

# modèles 3D (testé avec Blender 5.2 ; ~1 min, ~4 min avec les aperçus Cycles)
blender -b --factory-startup --python demo/blender/build_models.py -- [--only booster|barge] [--preview]
```

`build_models.py` génère les textures en numpy (`blender/textures/`, ignoré par git), les exporte en WebP dans les
`.glb` avec des maillages compressés (meshopt) : 1,2 Mo pour la fusée, 1,6 Mo pour la barge. `--preview` rend des
images de contrôle dans `blender/previews/`.

## Contrat entre les modèles 3D et le visualiseur

### Repères
- Tout est en **mètres, z vers le haut**, comme MuJoCo. Les `.glb` sont exportés **sans conversion en y vers le haut**.
  Le visualiseur place la scène physique sous un groupe tourné de −90° autour de x.
- `booster.glb` : origine = origine du corps `fusee` de MuJoCo (milieu du réservoir, axe le long de z).
  Réservoir z ∈ [−5, 5], rayon 0,5. Pieds : sphères de 0,2 m centrées en (±2,1, 0, −5,9) et (0, ±2,1, −5,9).
- `barge.glb` : origine = origine du corps `barge` (surface du pont en z = 1, pont de 15 × 15 m). Mer en z = 0 (monde).

### Nœuds de `booster.glb` (tous enfants directs de la racine, transformations relatives à la racine)
| Nœud | Rôle |
|---|---|
| `body` | tout ce qui est fixe : réservoir, interétage, ailerons à grille, octaweb, moteurs éteints, goulotte |
| `engine_gimbal` | moteur central orientable ; origine au pivot. Rotation locale = Rx(gimbal_x·10°)·Ry(gimbal_y·10°) |
| `leg{i}_beam` | jambe i (1 : +x, 2 : +y, 3 : −x, 4 : −y), modélisée déployée ; origine à la charnière |
| `leg{i}_pusher_s{k}` | étages du vérin télescopique, k = 0…n−1 ; chacun est un tube le long de son +z local, de 0 à sa longueur |
| `leg{i}_foot` | pied (patin + rotule) ; origine au centre de la sphère physique du pied |

### `rig.json`
Écrit par `build_models.py` ; c'est la seule source de la géométrie côté visualiseur (aucune dimension recopiée).
Fusée : repère de la fusée, au repos (amortisseurs détendus, jambes déployées). Barge : repère de la barge.
```json
{
  "base_offset": -6.1,
  "engine": {"pivot": [0,0,-5.4], "exit": [0,0,-5.64], "exit_radius": 0.125},
  "legs": [{"hinge": [...], "axis": [...], "tip": [...], "foot": [...], "pusher_body": [...],
            "pusher_leg": [...], "stowed_angle": -1.97, "stages": [{"length": 0.62, "radius": 0.03}, ...]}],
  "rcs": [{"name": "rcs_a_out", "pos": [...], "dir": [...], "w": [wx, wy, wz]}],
  "barge": {"deck_top": 1.0, "deck_half": 7.5, "hull_half": 7.62,
            "lamps": [{"position": [...], "target": [0, 0, 1]}, ...]}
}
```
- **Géométrie** : `base_offset` (bas des pieds, site « base » de scene.xml) et `barge.deck_top` situent les pieds par
  rapport au pont ; `deck_half` borne le pont (au-delà, le jet va jusqu'à la mer) ; `hull_half` borde l'écume ;
  `lamps` place les projecteurs (devant chaque lentille) et leur cible.
- **Jambes** : l'amortisseur i donne `q` (de 0 détendu à −0,3 m) ; le pied monte de −q : `foot(q) = foot + (0, 0, −q)`.
  Le visualiseur tourne `leg{i}_beam` autour de `axis` passant par `hinge` d'un angle θ tel que
  `tip` tourné ait la hauteur `foot(q).z + (tip.z − foot.z)` ; le pied est placé en `foot(q)`, orienté comme la fusée.
  Le vérin va de `pusher_body` (fixe) à `pusher_leg` tourné de θ ; l'étage k a sa base en
  `pusher_body + u · k · (d − ℓ_k) / (n − 1)` (d = longueur courante, u = direction).
  `stowed_angle` : rotation (même axe) de la position déployée à la position repliée.
- **RCS** : `dir` = sens d'éjection du gaz. Intensité de la tuyère = clamp(w · rcs, 0, 1), avec `rcs` la commande
  normalisée (rcs_x, rcs_y, rcs_z) du vol.
- **Flamme** : sort de `engine.exit` le long de −z du moteur orienté, longueur ∝ `throttle`.

## Vols JSON (`web/public/flights/`)
`index.json` liste les vols. Chaque vol : `fields` (noms des colonnes), `samples` (une ligne par 1/100 s), `result`.
Colonnes : `t`, pose de la fusée `x y z qw qx qy qz`, pose de la barge `bx by bz bqw bqx bqy bqz`, amortisseurs
`leg1…leg4`, `throttle` (0 éteint, 0,6 à 1), `gimbal_x gimbal_y` (−1…1, × 10°), `rcs_x rcs_y rcs_z` (−1…1), `fuel` (kg).
Le moteur est coupé au premier contact (comme le Falcon 9).

```
uv run python demo/export/export_flights.py players/mathis/models/ppo-grouped-phase2.zip --phase 2 \
    --seeds 10000 10001 10002 --out demo/web/public/flights
```

## Visualiseur

Application Vite + TypeScript + Three.js, dans `web/`. Prérequis : Node.js 20 ou plus récent.

```
cd demo/web
npm install
npm run dev      # http://localhost:5173
npm run build    # vérifie les types puis produit dist/, statique, servable depuis n'importe quel chemin
```

- **Lecture** : espace (lecture / pause), R (recommencer), ← → (±2 s), − + (vitesse 0,25× à 4×), N / P (vol suivant / précédent),
  1 2 3 (caméras poursuite, pont, libre), H (masquer l'interface). « Enchaîner » passe au vol suivant à la fin.
- **Lien vers un moment** : `?graine=10001&phase=3&t=11.5&camera=pont&pause` (`phase` facultative) (caméras : `poursuite`, `pont`, `libre`).
- **Modèles** : `public/models/booster.glb` et `barge.glb` (meshopt et KTX2 acceptés), indispensables : sans eux la
  page affiche une erreur de chargement.
- **Jambes** : la physique les garde toujours déployées ; l'affichage les déploie en 1,5 s quand le bas des pieds passe
  sous 60 m au-dessus du pont, et au plus tard 4 s avant le premier contact.
- **Mer** (`scene/ocean.ts`) : houle de Gerstner (6 vagues de 8 à 70 m, ±0,35 m au plus) calculée dans le vertex shader
  sur une grille radiale de ~38 000 sommets qui suit la caméra, et un shader de surface dédié : Fresnel (sombre vu de
  haut, miroir du ciel en rasant), dégradé du ciel mesuré au chargement, reflet net et chemin de lumière du soleil,
  lumière turquoise dans les crêtes, petites vagues estompées au loin, écume autour de la coque, reflet de la flamme.
  Un seul passage, sans miroir plan.
- **Lumière** (`scene/environment.ts`) : heure dorée, soleil à 5° placé devant la caméra de poursuite et juste hors
  du cadre (contre-jour, liseré doré, ombres longues, reflets sur la mer) ; hautes lumières du ciel compressées pour
  que le soleil garde un petit halo sans envahir l'image.
- **Sources de lumière** : le moteur domine la scène au crépuscule (lumière ponctuelle orangée avec ombres : les jambes
  se dessinent sur le pont) ; les quatre projecteurs de la barge (`scene/bargeLights.ts`) éclairent le pont avec
  ombres, leur faisceau est visible dans l'air et leur lentille brille. Coût des ombres par image : soleil 4096²,
  projecteurs 4 × 1024², moteur 6 × 512² (si besoin de gagner en fluidité, retirer d'abord les ombres des projecteurs).
- **Étalonnage** (`scene/renderer.ts`) : ombres bleu-vert et hautes lumières orangées, contraste en S doux, légère
  aberration chromatique sur les bords, vignettage, grain fin.
- **Brume d'horizon** (`scene/environment.ts`) : sa couleur est mesurée dans le ciel juste au-dessus de l'horizon et sert
  au bas du ciel, à la mer et aux objets : l'horizon est un fondu, pas une ligne.
- **Effets** : flamme en volume, d'après les images d'atterrissage du Falcon 9 (marche de rayons de 40 pas décalés d'un motif fixe
  par pixel : ni tranches ni grain ; avec auto-absorption : même éclat de profil ou dans l'axe). Jet aux bords nets et à stries fines, disques de Mach discrets en losanges, cœur presque blanc,
  frange jaune-orangé ; la tuyère centrale est pleine de lumière, les autres ne sont jamais recouvertes ; le jet s'arrête
  au pont ; le feu qui s'y écrase est un effet de surface net (langues de feu qui fusent, bord déchiré). Le panache a l'inertie d'un vrai moteur (montée ~70 ms, extinction ~0,3 s) :
  les coupures de 0,1 s que fait la politique deviennent des baisses d'intensité, le HUD montre la vraie commande.
  lumière vacillante, lueur d'impact,
  fumée et vapeur qui s'étalent sur le pont (particules douces : elles s'estompent à l'approche du pont ou de la mer, sans
  ligne de coupe), bouffées des RCS selon `rig.json`. Après un saut dans le vol, les effets
  rejouent les 2,5 s précédentes pour arriver avec leur fumée.

| Dossier `src/` | Rôle |
|---|---|
| `flight/` | lecture des vols (interpolation à 100 Hz), horloge de lecture |
| `rig/` | `rig.json`, animation des jambes (charnière, vérin télescopique, pied) et du moteur orientable |
| `scene/` | rendu (HDR, MSAA, halo), ciel, mer et soleil, chargement des modèles, projecteurs de la barge, caméras |
| `effects/` | flamme, fumée, RCS (particules instanciées) |
| `ui/` | HUD façon retransmission d'atterrissage (jauges en arc, horloge T+, frise de mission cliquable avec les événements du vol, issue), commandes et raccourcis |

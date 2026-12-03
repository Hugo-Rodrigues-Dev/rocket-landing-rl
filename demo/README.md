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

Les modèles et les vols sont déjà dans `web/public/` :
- `flights/library/` : la bibliothèque de l'explorateur, 158 vols : scénario × pilote × graine (ci-dessous) ;
- `flights/story/` : les huit vols de l'histoire racontée par la démo et la présentation.

### Trois modes

| Mode | Pour quoi | Comment |
|---|---|---|
| **Teaser** (par défaut) | ouvrir la soutenance, une vidéo | ~45 s sur un extrait de la musique (la seule à en avoir) : échecs, silence, atterrissage sur le drop, chiffre, titre ; format cinéma, sans télémétrie |
| **Présentation** (`?mode=presentation&etape=N`) | la soutenance ([déroulé, répartition et notes](SOUTENANCE.md)) | 19 étapes en 6 sections numérotées (problème, MDP, phases, méthode avec le schéma du réseau et les versions successives du modèle, résultats, limites) : panneaux sur la scène 3D (tableaux, formules en MathML), vols avec arrêts sur image. Comme les animations d'une diapositive, chaque appui sur → espace Entrée Page suivante (télécommande) fait une seule chose : quitter l'arrêt affiché, sinon aller au prochain arrêt ou au résultat du vol, sinon passer à l'étape suivante. Maj + → passe directement à l'étape suivante, ← Page précédente revient à la précédente, R rejoue l'étape ; fondu depuis le noir à chaque saut |
| **Explorateur** (`?mode=explorer&scenario=phase3&pilote=final&graine=10001`) | inspecter n'importe quel vol | scénario, pilote et départ au choix ; barre de lecture, vitesses, caméras, trajectoire (T) |

Touche D : passe d'un mode au suivant. Tout le contenu est écrit une seule fois, dans `web/src/story/story.ts`.

**Arrêts sur image** (démo et présentation) : le vol se fige, la caméra s'approche en douceur (fusée, jambes, barge),
des étiquettes accrochées aux objets 3D expliquent (dimensions, actionneurs, critères de réussite, vagues), puis la
caméra recule et le vol reprend. Les étiquettes se rangent en colonnes à l'extérieur de l'objet montré, dans l'ordre de leurs
points : elles ne le couvrent pas et leurs traits ne se croisent pas (`web/src/ui/annotations.ts`). La télémétrie s'efface pendant l'arrêt. En présentation, l'arrêt attend l'orateur.

**Le modèle final** est décrit à un seul endroit, `web/src/story/model.ts` (fichier, chiffres du contrat et de
l'évaluation large, allumages) : pour en changer, modifier ce fichier et réexporter les vols 04, 06, 07, 08 et 09.

**Échecs** : la simulation s'arrête au moment où l'épisode est perdu ; l'image montre ensuite une suite plausible
pendant 8 s (`web/src/effects/failure.ts`), qui n'est pas simulée : explosion au contact au-delà de 4 m/s, bascule de
la fusée autour de son pied puis explosion si elle touche penchée de plus de 8°, rien si elle touche droite et de peu
(seul le verdict le dit), chute libre, gerbe d'eau et naufrage pour une fusée tombée à la mer ou perdue. Plan large et son (souffle, grondement, gerbe).

**L'histoire** (vols de `flights/story/`) :

| Chapitre | Vol | Ce qu'il montre |
|---|---|---|
| Point de départ | `01-hasard` : commandes au hasard, phase 2, graine 10 003 | arrêt « l'agent » ; la fusée tombe à la mer |
| Phase 0 | `02-barge-fixe` : `ppo-grouped-phase0`, phase 0, graine 10 002 | premier atterrissage (sur le premier drop) ; arrêt « réussite » |
| Phase 2 | `03-carburant-echec` : `ppo-grouped-phase0` en phase 2 (`--set rcs_phase=4`), graine 10 008 | le modèle de phase 0 touche à 7,9 m/s : explosion |
| | `04-carburant-reussite` : `ppo-final-phase2`, même départ | posée en un seul allumage |
| Phase 3 | `05-vagues-echec` : `ppo-grouped-phase2` en phase 3, graine 10 001 | arrêt « la barge bouge » ; réservoir vide, 2,3 m/s : bascule puis explosion |
| | `06-vagues-reussite` : `ppo-final-phase2`, même départ | posée ; puis le panneau « Pourquoi sans vagues ? » |
| S'adapter | `07-adaptation-decalage` (graine 10 032 : 29 m du centre, penchée de 10°), `08-adaptation-derive` (10 037 : 30 m) : `ppo-final-phase2`, phase 3 | sur le second drop, puis 16 mesures plus tard |
| Limite (présentation) | `09-limite` : `ppo-final-phase2`, phase 3, graine 10 054 | un des rares échecs : départ à 30 m du centre et 91 m de haut, réservoir vide, à l'eau |

Les chiffres des panneaux viennent du code (`players/mathis/src/rocket_mathis` : `config.py`, `observation.py`,
`reward.py`, `scene.xml`) et du journal (`players/mathis/README.md`). Deux écarts avec `CONTRACT.md`, à connaître :
le code utilise 50 kg de carburant (contrat v2 ; le contrat écrit encore 80 kg) et active les RCS dès la phase 2 (le
contrat les prévoit en phase 4). Le panneau SAC/TD3/TQC reprend les journaux de Hugo et Quentin (branche `main` :
`players/hugo/docs/EXPERIENCES.md`, `players/quentin/MODELE_REFERENCE.md`) ; le 95 % de SAC chez Hugo vient d'un
modèle non publié (82 % dans un journal plus ancien).

**Bibliothèque de l'explorateur** (`flights/library/<pilote>/<scénario>-<graine>.json`, `index.json`) :

| Pilote | Modèle | Scénarios | Graines |
|---|---|---|---|
| `final` | `ppo-final-phase0` (phases 0 et 1), `ppo-final-phase2` (phases 2 à 4 et bonus, un seul allumage) | phases 0 à 4 ; bonus 200–300 m (100 kg), phases 2 et 3 | 10 000–10 009 ; bonus 10 000–10 005 |
| `etape2` | `ppo-grouped-phase2` | phases 2 et 3 | 10 000–10 005 |
| `etape1` | `ppo-grouped-phase0` | phases 0 à 3 (`--set rcs_phase=4` en phases 2 et 3) | 10 000–10 005 |
| `hasard` | commandes au hasard | phases 0 à 3 | 10 000–10 003 |

Les modèles entraînés en phase 2 ne se rejouent pas en phases 0 et 1 (27 observations attendues, 26 fournies).

Le teaser (`web/src/show/teaser.ts`) s'écrit en mesures autour du drop (la première mesure dont l'énergie double) :
deux échecs sur la partie énergique, une phrase sur le noir du break, un départ difficile qui touche le pont sur le
drop, deux réussites, le chiffre et le titre. Un plan, un angle, toujours du même côté : travelling à hauteur de la
fusée, contre-plongée immersive depuis le pont (l'échec qui explose plein cadre, l'atterrissage sur le drop, où
l'éclair couvre la coupe), téléobjectif depuis la mer pour la grande descente et le final, poursuite. La focale s'élargit pour que la fusée
tienne entre les bandes noires ; caméra à l'épaule (mouvements lents, à la mesure de la focale), horizon penché en
contre-plongée et en travelling, étalonnage poussé (contraste, halo, grain, vignettage calé sur l'image visible). Transitions : coupes sur la mesure dans le chaos, noir sur le break, passages au noir
brefs dans le montage ; au final la caméra s'approche, l'image s'éteint sous le titre. Chaque texte a son entrée
animée et dure ce qu'il faut pour le lire. Sans musique, même montage à 129 bpm.

## Régénérer

```
# bibliothèque de l'explorateur : une commande par pilote et par scénario (depuis la racine du dépôt), par exemple
uv run python demo/export/export_flights.py players/mathis/models/ppo-final-phase2.zip --phase 3 --set single_burn=true \
    --seeds 10000 10001 10002 10003 10004 10005 10006 10007 10008 10009 --out demo/web/public/flights/library/final --name phase3
# puis fusionner les index.json de chaque pilote en flights/library/index.json (champs `pilot` et `scenario` en plus)

# vols de l'histoire : voir le tableau des modes (modèle, phase, graine), puis renommer selon story.ts ; par exemple
uv run python demo/export/export_flights.py random --phase 2 --seeds 10003 --out /tmp/story --name hasard
uv run python demo/export/export_flights.py players/mathis/models/ppo-grouped-phase0.zip --phase 2 \
    --set rcs_phase=4 --seeds 10008 --out /tmp/story --name echec
# bonus : départs de 200 à 300 m, 100 kg de carburant
uv run python demo/export/export_flights.py players/mathis/models/ppo-final-phase2.zip --phase 2 \
    --set single_burn=true start.altitude=200,300 end.max_altitude=400 end.max_time=45 fuel.mass=100 \
    --seeds 10002 --out /tmp/story --name haut

# modèles 3D (testé avec Blender 5.2 ; ~1 min, ~4 min avec les aperçus Cycles)
blender -b --factory-startup --python demo/blender/build_models.py -- [--only booster|barge] [--preview]
```

`build_models.py` génère les textures en numpy (`blender/textures/`, ignoré par git), les exporte en WebP dans les
`.glb` avec des maillages compressés (meshopt) : 1,2 Mo pour la fusée, 1,6 Mo pour la barge. `--preview` rend des
images de contrôle dans `blender/previews/`.

### Exporter la vidéo

```
# le visualiseur servi (npm run dev), Google Chrome et ffmpeg installés ; depuis la racine du dépôt
uv run demo/export/record_video.py --url http://localhost:5173/ --out demo/export/out/demo.mp4
uv run demo/export/record_video.py --from 40 --to 60 --out essai.mp4   # un extrait (heures du spectacle)
```

La page ouverte avec `?record` (`web/src/record.ts`) ne tourne plus en temps réel : chaque image avance le temps
d'exactement 1/60 s, quelle que soit la durée de son rendu, et le script en fait une capture (HUD compris, rendu à
deux fois la définition puis réduit : pas de crénelage). Le son (moteur, musique, limiteur) est calculé en même
temps dans un `OfflineAudioContext` suspendu à chaque image, donc calé à l'échantillon près sur l'image. Environ
20 min pour le spectacle entier en 1080p60 sur un M1 Pro. La vidéo contient la musique : ne pas la publier.

## Son et musique

Le son de la scène est **entièrement synthétisé** (`web/src/audio/sound.ts`, Web Audio, aucun fichier) :
- **moteur** : d'abord le crépitement des ondes de choc du jet (rafales d'impulsions en « N » et gros « pops », la
  signature d'un moteur-fusée à l'oreille), puis un rugissement saturé (distorsion douce : le grain déchiré) et un
  grondement grave, qui tremblent tous deux (battement sous 40 Hz) ; tout suit la poussée affichée par la flamme,
  redouble quand le jet frappe le pont, et la mer s'efface dessous ;
- **allumage** (« whoomp »), **RCS** (sifflements d'azote), **contact** (coup sourd et résonances métalliques selon
  la vitesse d'impact), **ambiance** (houle et vent) ;
- **spatialisation** : source à la tuyère (HRTF), auditeur à la caméra, retard de la vitesse du son (343 m/s, d'où
  un léger Doppler), absorption des aigus avec la distance ; limiteur en sortie.

La **musique** est facultative et n'est pas publiée (droits) : déposer un morceau en `web/public/audio/music.mp3`,
puis l'analyser :

```
uv run python demo/export/analyze_music.py demo/web/public/audio/music.mp3   # écrit music.json (tempo, drops)
```

Le visualiseur (`web/src/audio/music.ts`) cale le **drop sur le contact** de la fusée avec le pont : la descente se
fait sur la montée, le morceau explose au contact. Le morceau est décodé en mémoire et joué sur l'horloge audio, à
l'échantillon près, et c'est lui qui fait avancer l'image pendant qu'il joue : image et musique ne dérivent pas.
En mode teaser, la position dans le morceau suit le montage ; en mode explorateur, il suit la lecture (pause,
sauts), se tait aux vitesses autres que ×1 et alterne les drops d'un vol à l'autre. L'image suit le morceau : bandes cinéma qui se referment pendant les deux mesures
avant le drop, éclair et secousse au drop, puis pulsation discrète de l'image et du HUD sur les temps.

Le navigateur n'autorise le son qu'après un geste : premier clic ou première touche. Touches S (son) et M (musique) ;
bouton « Son » dans l'explorateur.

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
uv run python demo/export/export_flights.py players/mathis/models/ppo-final-phase2.zip --phase 2 --set single_burn=true \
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

- **Lecture** : espace (lecture / pause), R (recommencer), ← → (±2 s), H (masquer l'interface), S (son), M (musique,
  démo seulement), D (mode suivant). En présentation, → ← avancent et reculent d'une étape. En explorateur seulement :
  − + (vitesse 0,5× à 4×), N / P (départ suivant / précédent), T (trajectoire), 1 2 3 (caméras poursuite, pont,
  libre) ; le départ suivant se lance à la fin du vol. Démo et présentation n'affichent aucune commande : tout se
  fait au clavier (ou à la télécommande).
- **Lien vers un moment** : démo `?t=48&pause` (heure du spectacle) ; présentation `?mode=presentation&etape=7` ;
  explorateur `?mode=explorer&scenario=phase3&pilote=final&graine=10001&t=11.5&camera=pont&pause` (scénarios :
  `phase0` à `phase3`, `bonus2`, `bonus3` ; pilotes : `final`, `etape2`, `etape1`, `hasard` ; caméras : `poursuite`,
  `pont`, `libre`).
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
| `story/` | l'histoire : textes, vols, graphiques, verdicts en clair |
| `show/` | teaser (montage sur la musique) et présentation (étapes, arrêts sur image, découpage de caméra) |
| `flight/` | lecture des vols (interpolation à 100 Hz), horloge de lecture |
| `rig/` | `rig.json`, animation des jambes (charnière, vérin télescopique, pied) et du moteur orientable |
| `scene/` | rendu (HDR, MSAA, halo), ciel, mer et soleil, chargement des modèles, projecteurs de la barge, caméras |
| `effects/` | flamme, fumée, RCS (particules instanciées) |
| `audio/` | son synthétisé (moteur, RCS, contact, ambiance, spatialisation) et musique calée sur le vol |
| `ui/` | HUD (jauges en arc, temps du vol, frise cliquable avec les événements du vol, issue), commandes de l'explorateur et raccourcis |

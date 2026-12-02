# Références du modèle 3D

Le booster et la barge sont **inspirés** du premier étage du Falcon 9 Block 5 et des drone ships de SpaceX. Ils sont
modélisés de zéro par script (`demo/blender/`) : aucun modèle 3D, aucune texture ni aucun logo externe n'est utilisé.
Les dimensions suivent la physique du contrat (fusée de 10 m × 1 m) ; les proportions et les détails, le vrai booster
ramené à un diamètre de 1 m (3,66 m en vrai).

## Ce qui a été repris, et d'où

| Élément | Choix du modèle | Source |
|---|---|---|
| Jambes | 4, en carbone noir, triangle effilé ; charnière sur la jupe arrière ; vérin télescopique (déploiement à l'hélium, nid d'abeilles écrasable) logé dans la jambe repliée ; patin sur rotule | [Spaceflight Now (2014)](https://spaceflightnow.com/2014/12/17/rocket-landing-experiment-on-tap-after-spacex-cargo-launch/), [Teslarati](https://www.teslarati.com/spacex-starts-falcon-9-landing-leg-retraction/), [A. Cortiella](http://alexcortiella.com/aerospace/2020/05/03/F9-booster-recovery/), [Wikipédia : essais d'atterrissage](https://en.wikipedia.org/wiki/Falcon_9_first-stage_landing_tests) |
| Position des jambes | aux pieds de `scene.xml` (rayon 2,1 m, bas à −6,1 m) ; les ailerons à grille sont au-dessus d'elles, comme sur le vrai | photos d'atterrissage ci-dessous |
| Ailerons à grille | 4, titane brut, treillis à 45°, charnière à la base de l'interétage, déployés à l'horizontale | [Spaceflight Now (2017)](https://spaceflightnow.com/2017/06/25/falcon-9-rocket-launching-sunday-sports-fin-upgrade/), [SpaceX](https://www.spacex.com/vehicles/falcon-9), [Smithsonian](https://airandspace.si.edu/collection-objects/grid-fin-rocket-launch-vehicle-falcon-9/nasm_A20220607000) |
| RCS | 2 modules d'azote en haut de l'interétage, à 180°, entre deux ailerons ; 4 tuyères chacun (extérieure, gauche, droite, arrière) | [A. Cortiella](http://alexcortiella.com/aerospace/2020/05/03/F9-booster-recovery/), [IRJMETS (2021)](https://www.irjmets.com/uploadedfiles/paper/volume_3/issue_9_september_2021/16084/final/fin_irjmets1631594945.pdf) |
| Interétage | composite carbone noir (Block 5), ouvert en haut, poussoir de séparation au centre | [Wikipédia : Falcon 9 Full Thrust](https://en.wikipedia.org/wiki/Falcon_9_Full_Thrust), [Spaceflight Now (2018)](https://spaceflightnow.com/2018/05/07/first-launch-of-enhanced-version-of-spacexs-falcon-9-set-for-thursday/) |
| Moteurs | 9 Merlin (8 en couronne, 1 central, seul allumé à l'atterrissage et seul orientable ici), sortie de 0,92 m (0,25 m ici), anneau collecteur, couverture thermique noire | [Wikipédia : Merlin](https://en.wikipedia.org/wiki/SpaceX_Merlin), [Wikipédia : Falcon 9 Block 5](https://en.wikipedia.org/wiki/Falcon_9_Block_5) |
| Revêtement | peinture blanche, suie de kérosène en traînées surtout en bas, zones propres sous les jambes repliées, goulotte noire | photos ci-dessous |
| Barge | acier gris, cercle et croix blancs, brûlure au centre, murs anti-souffle, garde-corps ; carrée de 15 m (contrat) au lieu de 91 × 52 m | [Wikipédia : ASDS](https://en.wikipedia.org/wiki/Autonomous_spaceport_drone_ship), [Orbital Radar](https://orbitalradar.com/recovery-fleet/octagrabber) |

Le nom peint sur la coque, « JUST READ THE REWARD », est un clin d'œil à la barge *Just Read the Instructions*.

## Photos de référence (Wikimedia Commons)

- [B1063 sur OCISLY, vue 1](https://commons.wikimedia.org/wiki/File:Falcon_9_B1063_booster_2023-07-10_on_OCISLY_01.jpg) et [vue 3](https://commons.wikimedia.org/wiki/File:Falcon_9_B1063_booster_2023-07-10_on_OCISLY_03.jpg) : pont, cible, suie, jambes vues de haut
- [Booster DM-2 réutilisé](https://commons.wikimedia.org/wiki/File:The_SpaceX_DM-2_Booster,_now_Flight_Proven_(50608167831).jpg) : interétage noir, anneau de séparation, suie
- [Premier étage en hangar](https://commons.wikimedia.org/wiki/File:Falcon_9_first_stage_in_hangar_(24175842475).jpg) : aileron replié à la base de l'interétage
- [Octaweb](https://commons.wikimedia.org/wiki/File:SpaceX_Falcon_9_Octaweb_(29255024784).jpg) : tuyères, anneau collecteur, jupe matelassée, charnière et vérin des jambes
- [Ailerons en titane](https://commons.wikimedia.org/wiki/File:Second-generation_titanium_grid_fins,_Iridium-2_Mission_(35533873795).jpg), [ailerons repliés](https://commons.wikimedia.org/wiki/File:Falcon_9_grid_fins_(29255027214).jpg)
- [Jambe exposée à Hawthorne](https://commons.wikimedia.org/wiki/File:Falcon_9_landing_leg_in_SpaceX_headquarters,_Hawthorne_California_(11360768016).jpg) : forme en A
- [Booster juste avant le contact](https://commons.wikimedia.org/wiki/File:SpaceX_booster_about_to_touchdown_on_their_drone_ship_in_the_Atlantic_(17149769351).jpg) : panache et jambes
- [OCISLY vide (2017)](https://commons.wikimedia.org/wiki/File:ASDS_OCISLY_in_March_2017.jpg) : pont, murs, coque

## Écarts assumés avec le vrai booster

- **Jambes plus courtes** (1,7 m pour un diamètre, 2,7 sur le vrai) : leur pied est imposé par la physique du contrat.
- **Un seul moteur orientable** (contrat), mais les 8 autres sont dessinés.
- **Pas de logo, de drapeau ni de marque.**
- **Barge carrée de 15 m** : en dehors du pont, l'environnement compte « à l'eau ».

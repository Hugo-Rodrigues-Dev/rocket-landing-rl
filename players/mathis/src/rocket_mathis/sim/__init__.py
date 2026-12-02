"""La physique : la scène MuJoCo et ce qui s'y passe, sans Gymnasium ni apprentissage.

scene.py    la scène (scene.xml), ses dimensions et ses noms
engine.py   le moteur : poussée orientable et RCS
rocket.py   la fusée : masse et carburant, inclinaison, rayon de contact
barge.py    la barge : dérive (phase 1), vagues (phase 3), commande de ses actionneurs
sensors.py  ce que mesure l'agent : position et vitesse par rapport au pont, contacts
wind.py     le vent : vent moyen, rafales, traînée sur la fusée (phase 4)
"""

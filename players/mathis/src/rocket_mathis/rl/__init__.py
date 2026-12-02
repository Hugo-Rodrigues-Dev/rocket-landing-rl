"""Apprentissage par renforcement (Stable-Baselines3).

networks.py   architectures (MLP de SB3, réseau grouped) et transfert de poids entre phases
models.py     création des modèles PPO, SAC, TD3 ; politique déterministe ; gel de la politique
callbacks.py  curriculum de départ, évaluation périodique et meilleur modèle
jumpstart.py  le PD pilote le début des épisodes d'entraînement
train.py      l'entraînement en ligne de commande
"""

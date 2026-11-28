"""Point d'entrée de l'entraînement PPO."""

from stable_baselines3 import PPO

from rocket_quentin.common.reward import SAC_DISCOUNT
from rocket_quentin.common.train import train

PPO_SETTINGS = {
    "learning_rate": 3e-4,
    "n_steps": 2_000,
    "batch_size": 100,
    "n_epochs": 10,
    "gamma": SAC_DISCOUNT,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "ent_coef": 0.0,
}


def main() -> None:
    train(PPO, PPO_SETTINGS)


if __name__ == "__main__":
    main()

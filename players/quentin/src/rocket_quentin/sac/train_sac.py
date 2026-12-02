"""Point d'entrée de l'entraînement SAC."""

from stable_baselines3 import SAC

from rocket_quentin.common.reward import SAC_DISCOUNT
from rocket_quentin.common.train import train

SAC_SETTINGS = {
    "learning_rate": 3e-4,
    "gamma": SAC_DISCOUNT,
    "buffer_size": 100_000,
    "learning_starts": 500,
    "batch_size": 128,
    "tau": 0.005,
    "train_freq": 1,
    "gradient_steps": 1,
    "ent_coef": "auto",
    "target_entropy": "auto",
    "policy_kwargs": {"net_arch": [64, 64]},
}


def main() -> None:
    train(SAC, SAC_SETTINGS)


if __name__ == "__main__":
    main()

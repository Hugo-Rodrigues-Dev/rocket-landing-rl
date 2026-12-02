"""Table des phases disponibles, partagée par les commandes de Hugo."""

from dataclasses import dataclass

from rocket_hugo.simulation.env import RocketLandingEnv
from rocket_hugo.simulation.phase1_env import MovingBargeEnv
from rocket_hugo.simulation.phase2_env import ContractFuelBargeEnv
from rocket_hugo.simulation.phase3_4_env import WaveBargeEnv, WindBargeEnv

OFFICIAL_SEEDS = range(10_000, 10_100)


# Chaque phase garde son simulateur et ses départs de développement.
@dataclass(frozen=True)
class Phase:
    label: str
    environment: type[RocketLandingEnv]
    development_seeds: range
    success_threshold: int


PHASES = {
    0: Phase("Barge fixe", RocketLandingEnv, range(7200, 7220), 95),
    1: Phase("Barge mobile", MovingBargeEnv, range(7300, 7320), 90),
    2: Phase("Barge mobile, carburant et RCS", ContractFuelBargeEnv, range(7400, 7420), 85),
    3: Phase("Barge à vagues", WaveBargeEnv, range(7500, 7520), 80),
    4: Phase("Barge à vagues et vent", WindBargeEnv, range(7700, 7720), 75),
}

"""Premier palier de pilotage direct, isolé des départs du contrat."""

from rocket_hugo.env import RocketLandingEnv, StartRanges

DIRECT_STARTS = ("contract", "near-deck")
NEAR_DECK_SEEDS = range(7500, 7520)


# Change uniquement le départ pour rendre les premières poses accessibles à l'exploration.
class NearDeckEnv(RocketLandingEnv):
    start_ranges = StartRanges((0.04, 0.10), 0.35, (-0.55, -0.25), 0.10, 0.75)

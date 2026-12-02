"""Compatibilité avec les imports de l'expérience initiale de phase 0."""

from rocket_hugo.landing_experiment import CONTROL_MODES as CONTROL_MODES
from rocket_hugo.landing_experiment import LandingExperiment
from rocket_hugo.landing_experiment import apply_residual as apply_residual
from rocket_hugo.landing_experiment import evaluate as evaluate
from rocket_hugo.phases import OFFICIAL_SEEDS as OFFICIAL_SEEDS
from rocket_hugo.phases import PHASES

DEVELOPMENT_SEEDS = PHASES[0].development_seeds
Phase0Experiment = LandingExperiment

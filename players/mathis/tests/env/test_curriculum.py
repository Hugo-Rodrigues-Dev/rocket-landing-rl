"""Vérifications du curriculum : la difficulté ne change que le départ, entre facile et contrat."""

import numpy as np
import pytest

from rocket_mathis.env import RocketLandingEnv, decode
from rocket_mathis.env.config import EASY_START, EnvConfig


def test_difficulty_bounds():
    full = EnvConfig()
    assert full.at_difficulty(1.0) == full
    easy = full.at_difficulty(0.0)
    assert easy.start == EASY_START
    assert full.at_difficulty(-1) == easy and full.at_difficulty(2) == full


def test_difficulty_only_changes_the_start():
    full, half = EnvConfig(phase=1), EnvConfig(phase=1).at_difficulty(0.5)
    changed = {k for k in full.__dataclass_fields__ if getattr(full, k) != getattr(half, k)}
    assert changed <= {"start", "waves", "wind"}  # le départ, l'amplitude des vagues et du vent
    assert half.waves.tilt_period == full.waves.tilt_period and half.end == full.end
    assert half.start.altitude == pytest.approx(((2 + 80) / 2, (6 + 120) / 2))


def test_env_applies_difficulty_at_next_reset():
    env = RocketLandingEnv()
    env.set_difficulty(0.0)
    altitudes = [decode(env.reset(seed=s)[0])["position"][2] for s in range(30)]
    assert max(altitudes) <= 6.0 + 1e-3
    env.set_difficulty(1.0)
    altitudes = [decode(env.reset(seed=s)[0])["position"][2] for s in range(30)]
    assert min(altitudes) >= 80.0 - 1e-3
    assert np.mean(altitudes) > 90


def test_mixed_difficulty_keeps_easy_starts_and_trains_at_the_top():
    """Curriculum mélangé : la moitié des départs dans la tranche haute, l'autre entre 0 et d."""
    env = RocketLandingEnv()
    env.set_difficulty(1.0, mixed_band=0.1)
    starts = []
    for s in range(400):
        obs, _ = env.reset(seed=s)
        starts.append((env._start_difficulty, decode(obs)["position"][2]))
    difficulties, altitudes = np.array(starts).T
    assert 0.45 <= np.mean(difficulties >= 0.9) <= 0.65  # ≈ 0,5 + 0,5 × 0,1
    assert altitudes.min() < 20 and altitudes.max() > 80
    env.set_difficulty(1.0)  # sans mélange : départs du contrat
    assert min(decode(env.reset(seed=s)[0])["position"][2] for s in range(30)) >= 80.0 - 1e-3


def test_curriculum_ignores_easy_successes():
    """Le seuil se juge sur la tranche haute : réussir les départs faciles ne fait pas monter."""
    from rocket_mathis.rl.callbacks import CurriculumCallback

    class Fake:  # tient lieu du modèle SB3, de son environnement et de son journal
        num_timesteps = 0

        def get_env(self):
            return self

        def env_method(self, *args, **kwargs):
            pass

        def record(self, *args, **kwargs):
            pass

        @property
        def logger(self):
            return self

    cb = CurriculumCallback(window=10)
    cb.init_callback(Fake())
    cb.difficulty = 0.5
    easy = {"outcome": "landed", "start_difficulty": 0.1}
    hard = {"outcome": "crash", "start_difficulty": 0.45}
    for info in [easy] * 50 + [hard] * 10:
        cb.locals = {"dones": [True], "infos": [info]}
        cb._on_step()
    assert cb.difficulty == 0.5
    for _ in range(10):
        cb.locals = {"dones": [True], "infos": [{"outcome": "landed", "start_difficulty": 0.48}]}
        cb._on_step()
    assert cb.difficulty == 0.6


def test_curriculum_judged_on_deterministic_flights():
    """Avec judge_envs, on monte sur des vols sans bruit, et seulement tous les judge_every pas."""
    from rocket_mathis.control import PDController
    from rocket_mathis.env import RocketLandingEnv
    from rocket_mathis.env.config import EnvConfig
    from rocket_mathis.rl.callbacks import CurriculumCallback

    pd = PDController()

    class Fake:  # modèle SB3 piloté par le PD, qui exige le mode déterministe
        num_timesteps = 0

        def get_env(self):
            return self

        def env_method(self, *args, **kwargs):
            pass

        def record(self, *args, **kwargs):
            pass

        @property
        def logger(self):
            return self

        def predict(self, obs, deterministic=False):  # en lot, comme SB3
            assert deterministic
            return np.stack([pd(o) for o in obs]), None

    model = Fake()
    envs = [RocketLandingEnv(EnvConfig()) for _ in range(3)]
    cb = CurriculumCallback(judge_envs=envs, judge_episodes=3, judge_every=1_000)
    cb.init_callback(model)
    cb.difficulty = 0.5
    crash = {"outcome": "crash", "start_difficulty": 0.5}  # l'entraînement bruité échoue…
    cb.locals = {"dones": [True], "infos": [crash]}
    model.num_timesteps = 500
    cb.on_step()  # on_step recopie num_timesteps du modèle
    assert cb.difficulty == 0.5  # pas encore l'heure de juger
    model.num_timesteps = 1_000
    cb.on_step()
    assert cb.difficulty == 0.6  # … mais les vols déterministes se posent


def test_waves_grow_with_difficulty():
    """Phase 3 : pont calme au départ facile, vagues du contrat au niveau 1 et à l'évaluation."""
    full = EnvConfig(phase=3)
    env = RocketLandingEnv(full)
    amplitudes = {}
    for d in (0.0, 0.5, 1.0):
        env.set_difficulty(d)
        env.reset(seed=0)
        amplitudes[d] = env.barge.waves[:, 0].copy()
    assert not amplitudes[0.0].any()
    np.testing.assert_allclose(amplitudes[0.5], amplitudes[1.0] / 2)
    np.testing.assert_allclose(amplitudes[1.0], [0.5, np.radians(2.1), np.radians(2.1)])
    assert full.at_difficulty(0.0).contract().waves.heave == 0.5  # l'évaluation garde les vraies vagues
    fixed = EnvConfig(phase=3).with_overrides(["waves.curriculum=false"]).at_difficulty(0.0)
    assert fixed.waves.heave == 0.5 and fixed.waves.tilt_deg == 2.1  # vagues du contrat dès le départ


def test_curriculum_can_start_at_the_contract_level():
    """Modèle repris d'une phase précédente : le curriculum part du niveau 1 (départs mélangés)."""
    from rocket_mathis.rl.callbacks import CurriculumCallback

    calls = []

    class Fake:
        num_timesteps = 0

        def get_env(self):
            return self

        def env_method(self, *args, **kwargs):
            calls.append((args, kwargs))

    cb = CurriculumCallback(start=1.0)
    cb.init_callback(Fake())
    cb._on_training_start()
    assert cb.difficulty == 1.0
    assert calls == [(("set_difficulty", 1.0), {"mixed_band": 0.1})]
    assert CurriculumCallback().difficulty == 0.0

"""Vérifie l'arrêt sur régression et la chaîne de phases du mode nuit."""

import json
from argparse import Namespace

from rocket_hugo.training import train_direct


def test_night_restores_twice_then_stops_at_the_third_low_score(tmp_path, monkeypatch):
    recovered_seeds = []

    class Agent:
        gamma = 0.995
        num_timesteps = 0

        def learn(self, *, total_timesteps, reset_num_timesteps):
            assert not reset_num_timesteps
            self.num_timesteps += total_timesteps

        def save(self, path):
            path.write_text("checkpoint", encoding="utf-8")

        @classmethod
        def load(cls, path, *, env, device, seed):
            assert path.name == "best-full.zip" and path.is_file()
            recovered_seeds.append(seed)
            return cls()

    def low_score(*args, **kwargs):
        return {
            "landed": 5,
            "deck_contacts": 10,
            "median_final_distance_m": 4.0,
            "median_distance_m": 2.0,
            "median_peak_tilt_deg": 10.0,
            "tilt_out_of_bounds": 1,
            "outcomes": {"landed": 5, "timeout": 15},
        }

    monkeypatch.setattr(train_direct, "_make_model", lambda *args, **kwargs: Agent())
    monkeypatch.setattr(train_direct, "evaluate_model", low_score)
    out = tmp_path / "night"
    train_direct.main(
        [
            "--algo",
            "ppo",
            "--phase",
            "0",
            "--braking",
            "--level",
            "7",
            "--high-starts",
            "--night-hours",
            "1",
            "--block",
            "1024",
            "--full-check-interval",
            "1",
            "--out",
            str(out),
        ]
    )
    assert recovered_seeds == [1, 2]
    history = json.loads((out / "phase-0" / "history.json").read_text(encoding="utf-8"))
    assert [entry["low_checks"] for entry in history] == [1, 2, 3]
    assert (out / "phase-0" / "final.zip").is_file()
    assert not (out / "phase-1").exists()


def test_night_transfers_only_from_validated_checkpoints(tmp_path, monkeypatch):
    started = []

    def train(args):
        started.append((args.phase, args.resume, args.level, args.gif_seed))
        return args.out / "validated.zip"

    monkeypatch.setattr(train_direct, "train", train)
    root = tmp_path / "night"
    args = Namespace(out=root, algo="ppo", night_hours=1, phase=0, resume=None, level=7, gif_seed=7200)
    train_direct._train_night(args)
    assert started == [
        (0, None, 7, 7200),
        (1, root / "phase-0" / "validated.zip", 6, 7300),
        (2, root / "phase-1" / "validated.zip", 4, 7400),
        (3, root / "phase-2" / "validated.zip", 4, 7500),
        (4, root / "phase-3" / "validated.zip", 4, 7700),
    ]


def test_night_keeps_best_official_weights_below_validation_threshold(tmp_path, monkeypatch):
    scores = iter((87, 81))

    def evaluate(*args, **kwargs):
        return {"landed": next(scores), "deck_contacts": 100, "median_final_distance_m": 2.0}

    class Agent:
        num_timesteps = 1024

        def save(self, path):
            path.write_text(str(self.num_timesteps), encoding="utf-8")

    monkeypatch.setattr(train_direct, "evaluate_model", evaluate)
    args = Namespace(out=tmp_path, phase=1)
    model = Agent()
    assert train_direct._night_validation(model, args) is None
    model.num_timesteps = 2048
    assert train_direct._night_validation(model, args) is None
    best = json.loads((tmp_path / "best-official.json").read_text(encoding="utf-8"))
    assert best["landed"] == 87
    assert (tmp_path / best["checkpoint"]).read_text(encoding="utf-8") == "1024"
    assert not (tmp_path / "validated.zip").exists()

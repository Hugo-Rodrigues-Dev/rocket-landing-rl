"""Campagnes : ordre des runs, essais raccourcis, lecture des journaux et résumé sur les graines."""

import json

from rocket_mathis.experiments import runner, suites, summary, system


def test_plan_interleaves_seeds_and_keeps_trials_apart():
    runs = runner.plan("principal", None, 1.0)
    assert [r.name for r in runs[:3]] == [
        "principal-ppo-grouped-s0",
        "principal-ppo-mlp-s0",
        "principal-ppo-grouped-s1",
    ]
    trial = runner.plan("principal", [0], 0.01)
    assert [r.name for r in trial] == ["principal-essai0.01-ppo-grouped-s0", "principal-essai0.01-ppo-mlp-s0"]
    assert trial[0].steps == 15_000
    assert len(runner.plan("nuit", None, 1.0)) == 21


def test_ablation_command_passes_the_override():
    run = next(r for r in runner.plan("ablations", [0], 1.0) if r.config.name == "sans-cap")
    assert run.command(4)[-2:] == ["--set", "heading_frame=false"]


def test_summary_averages_over_seeds(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "RUNS_DIR", tmp_path)
    log_dir = tmp_path / "campagnes" / "principal"
    log_dir.mkdir(parents=True)
    runs = runner.plan("principal", [0, 1], 1.0)
    for run, success in zip(runs, [1.0, 0.5, 0.9, 0.5], strict=True):
        run.run_dir.mkdir()
        result = {"success_rate": success, "precision_median_m": 0.3, "impact_speed_mean": -0.5}
        (run.run_dir / "evaluation.json").write_text(json.dumps(result), encoding="utf-8")
        info = {"name": run.name, "minutes": 30.0, "steps_to_contract": 300_000}  # écrit par l'entraînement
        (run.run_dir / "run.json").write_text(json.dumps(info), encoding="utf-8")
    table = summary.summarize("principal", runs, log_dir)
    assert "| ppo-grouped | 2 | 95% ± 7% |" in table
    assert "300 000 ± 0" in table
    assert (log_dir / "resume.csv").exists() and (log_dir / "resume.md").exists()


def test_phase2_suite_compares_fuel_costs():
    from rocket_mathis.experiments import runner

    runs = runner.plan("phase2", None, 1.0)
    assert [r.name for r in runs] == [f"phase2-carburant-{w}-s0" for w in ("0", "0.5", "1", "2")]
    command = runs[2].command(3)
    assert command[command.index("--phase") + 1] == "2"
    assert command[-2:] == ["--set", "reward.w_fuel=1.0"]
    with system.keep_awake():  # ne plante pas, quel que soit le système
        pass


def test_phase2_seeds_suite_repeats_the_best_fuel_cost():
    from rocket_mathis.experiments import runner

    runs = runner.plan("phase2-graines", None, 1.0)
    assert [r.name for r in runs] == [f"phase2-graines-carburant-1-s{s}" for s in range(4)]
    assert all(r.config.phase == 2 and r.steps == 3_000_000 for r in runs)


def test_phase3_suite_is_end_to_end_ppo_on_four_seeds():
    from rocket_mathis.experiments import runner

    runs = runner.plan("phase3", None, 1.0)
    assert [r.name for r in runs] == [f"phase3-base-s{s}" for s in range(4)]
    assert all(r.config.phase == 3 and r.config.algo == "ppo" for r in runs)


def test_phase3_waves_suite_uses_the_wave_curriculum():
    from rocket_mathis.experiments import runner

    runs = runner.plan("phase3-vagues", None, 1.0)
    assert [r.name for r in runs] == [f"phase3-vagues-vagues-s{s}" for s in range(4)]
    assert "waves.curriculum=false" not in runs[0].command(8)
    assert "waves.curriculum=false" in runner.plan("phase3", None, 1.0)[0].command(8)


def test_transfer_suites_start_from_the_phase2_model():
    from rocket_mathis.experiments import runner

    assert suites.PHASE2_MODEL.exists()
    plain = runner.plan("phase3-transfert", None, 1.0)[0].command(8)
    level1 = runner.plan("phase3-transfert-n1", None, 1.0)[0].command(8)
    assert "--init" in plain and "--curriculum-start" not in plain
    assert level1[level1.index("--curriculum-start") + 1] == "1"


def test_damped_legs_suite_runs_phase2_and_a_phase3_transfer():
    from rocket_mathis.experiments import runner

    runs = runner.plan("jambes", None, 1.0)
    assert len(runs) == 8 and {r.config.phase for r in runs} == {2, 3}
    transfer = next(r for r in runs if r.config.phase == 3).command(8)
    assert "--init" in transfer and transfer[transfer.index("--critic-warmup") + 1] == "300000"

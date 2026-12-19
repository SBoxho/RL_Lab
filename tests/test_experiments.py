"""Saving/loading runs and the command-line interface."""

from __future__ import annotations

import numpy as np
import pandas as pd

from rl_traffic_lab.agents.baselines import make_baselines
from rl_traffic_lab.cli import main, run_training
from rl_traffic_lab.config import ExperimentConfig
from rl_traffic_lab.experiments import comparison_summary, list_runs, load_run, run_overview


def tiny_cfg(**train) -> ExperimentConfig:
    return ExperimentConfig(name="tiny test").with_updates(
        sim={"episode_duration": 200},
        train={
            "num_episodes": 4,
            "eval_every": 2,
            "eval_episodes_during_training": 1,
            "eval_episodes": 2,
            **train,
        },
    )


def test_save_and_load_round_trip(tmp_path):
    cfg = tiny_cfg()
    path = run_training(cfg, out=tmp_path, quiet=True)
    run = load_run(path)
    assert run.config == cfg
    assert len(run.episodes) == 4 and list(run.evals["episode"]) == [2, 4]
    assert set(run.comparison["controller"]) == {"Q-learning", *make_baselines(run.config)}
    for key in ("git_commit", "python", "versions", "created"):
        assert key in run.meta
    agent = run.load_agent()
    assert agent.episodes_trained == 4
    assert agent.visits.sum() > 0
    assert list_runs(tmp_path) == [path]
    assert run_overview(run)["episodes"] == 4


def test_saved_config_reproduces_the_run(tmp_path):
    first = load_run(run_training(tiny_cfg(), out=tmp_path, quiet=True))
    second = load_run(run_training(first.config, out=tmp_path, quiet=True))
    assert first.path != second.path
    assert np.array_equal(first.load_agent().q, second.load_agent().q)
    pd.testing.assert_frame_equal(
        first.episodes.drop(columns="wall_time"), second.episodes.drop(columns="wall_time")
    )
    pd.testing.assert_frame_equal(first.comparison, second.comparison)


def test_comparison_summary():
    df = pd.DataFrame(
        {
            "controller": ["a", "a", "b", "b"],
            "mean_wait": [1.0, 3.0, 5.0, 5.0],
            **{
                k: 0.0
                for k in [
                    "median_wait",
                    "p95_wait",
                    "max_wait",
                    "throughput",
                    "mean_queue",
                    "max_queue",
                    "starvation",
                    "switches_per_hour",
                    "total_reward",
                ]
            },
        }
    )
    s = comparison_summary(df)
    assert s.loc["a", "mean_wait"] == 2.0 and s.loc["b", "mean_wait_ci95"] == 0.0
    assert s.loc["a", "episodes"] == 2


def test_cli_train_list_eval_compare(tmp_path, capsys):
    cfg_file = tmp_path / "cfg.json"
    cfg_file.write_text(tiny_cfg().model_dump_json(), encoding="utf-8")
    out = tmp_path / "runs"
    assert (
        main(
            [
                "train",
                "--config",
                str(cfg_file),
                "--episodes",
                "3",
                "--reward",
                "throughput",
                "--out",
                str(out),
                "--quiet",
            ]
        )
        == 0
    )
    [run_path] = list_runs(out)
    run = load_run(run_path)
    assert run.config.train.num_episodes == 3 and run.config.reward.kind == "throughput"
    assert main(["list", "--root", str(out)]) == 0
    assert main(["eval", str(run_path), "--episodes", "2", "--scenario", "uneven"]) == 0
    assert "Mean wait" in capsys.readouterr().out
    assert main(["compare", str(run_path)]) == 0

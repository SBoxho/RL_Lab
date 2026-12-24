"""Headless command-line interface.

rl-traffic train   [options]          train, evaluate against baselines, save the run
rl-traffic eval    RUN [--episodes N] re-evaluate a saved agent (optionally on other traffic)
rl-traffic compare RUN [RUN ...]      compare the final evaluations of saved runs
rl-traffic list                       list saved runs
rl-traffic ui      [--port 8080]      start the interactive dashboard
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

from rl_traffic_lab.agents.baselines import make_baselines
from rl_traffic_lab.config import (
    ExperimentConfig,
    LearningRateSchedule,
    RewardKind,
    Scenario,
    Sight,
)
from rl_traffic_lab.evaluation import METRIC_LABELS, OPTIONAL_METRICS, compare
from rl_traffic_lab.experiments import (
    DEFAULT_ROOT,
    comparison_summary,
    eval_summary_to_row,
    list_runs,
    load_run,
    run_overview,
    save_run,
)
from rl_traffic_lab.junction import JUNCTIONS
from rl_traffic_lab.replay import Checkpoint, CheckpointRecorder
from rl_traffic_lab.training import DoneEvent, EpisodeEvent, EvalEvent, iter_training, make_agent


def format_comparison(rows: list[dict] | pd.DataFrame) -> str:
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    summary = comparison_summary(df)
    lines = []
    keys = [
        "mean_wait",
        "median_wait",
        "p95_wait",
        "max_wait",
        "throughput",
        "mean_queue",
        "starvation",
        "switches_per_hour",
        "total_reward",
    ]
    header = f"{'metric':<28}" + "".join(f"{name:>22}" for name in summary.index)
    lines.append(header)
    lines.append("-" * len(header))
    keys += [k for k in OPTIONAL_METRICS if k in summary]
    for key in keys:
        cells = "".join(
            f"{summary.loc[c, key]:>13.1f} +/- {summary.loc[c, f'{key}_ci95']:<6.1f}"
            for c in summary.index
        )
        lines.append(f"{METRIC_LABELS[key]:<28}{cells}")
    lines.append(
        f"(mean +/- 95% CI over {int(summary['episodes'].iloc[0])} evaluation episodes, "
        "identical traffic for every controller)"
    )
    return "\n".join(lines)


def run_training(
    cfg: ExperimentConfig,
    *,
    out: Path | None = DEFAULT_ROOT,
    quiet: bool = False,
    report_every: int = 25,
) -> Path | None:
    """Train, compare with baselines on matched evaluation seeds, and save."""
    agent = make_agent(cfg)
    episode_rows: list[dict] = []
    eval_rows: list[dict] = []
    checkpoints = [Checkpoint.of(agent)]
    recorder = CheckpointRecorder(cfg.train.num_episodes)
    t0 = time.perf_counter()
    for event in iter_training(cfg, agent):
        if isinstance(event, EpisodeEvent):
            s = event.summary
            episode_rows.append(s.as_row())
            if (checkpoint := recorder.record(agent)) is not None:
                checkpoints.append(checkpoint)
            if not quiet and ((s.episode + 1) % report_every == 0 or s.episode == 0):
                m = s.metrics
                print(
                    f"episode {s.episode + 1:5d} | eps={s.epsilon:.3f}"
                    f" | reward {m.total_reward:8.1f}"
                    f" | mean wait {m.mean_wait:6.1f}s | max wait {m.max_wait:6.0f}s"
                    f" | policy changes {s.policy_changes:3d} | states {s.states_visited}"
                )
        elif isinstance(event, EvalEvent):
            eval_rows.append(eval_summary_to_row(event.episode, event.summary))
            if not quiet:
                sm = event.summary
                print(
                    f"  -> greedy eval after {event.episode} episodes: mean wait "
                    f"{sm['mean_wait']['mean']:.1f} +/- {sm['mean_wait']['ci95']:.1f}s, "
                    f"reward {sm['total_reward']['mean']:.1f}"
                )
        elif isinstance(event, DoneEvent) and not quiet:
            print(
                f"training finished in {time.perf_counter() - t0:.1f}s "
                f"({event.episodes_completed} episodes)"
            )
    if not quiet:
        print(f"\nEvaluating on {cfg.train.eval_episodes} held-out traffic seeds ...")
    rows = compare({agent.name: agent} | make_baselines(cfg), cfg)
    if not quiet:
        print(format_comparison(rows))
    if out is None:
        return None
    path = save_run(cfg, agent, episode_rows, eval_rows, rows, root=out, checkpoints=checkpoints)
    if not quiet:
        print(f"\nSaved run to {path}")
    return path


def _config_from_args(args: argparse.Namespace) -> ExperimentConfig:
    cfg = (
        ExperimentConfig.model_validate_json(Path(args.config).read_text(encoding="utf-8"))
        if args.config
        else ExperimentConfig()
    )
    updates: dict[str, dict] = {"sim": {}, "traffic": {}, "reward": {}, "agent": {}, "train": {}}
    mapping = {
        "junction": ("sim", "junction"),
        "max_green": ("sim", "max_green"),
        "scenario": ("traffic", "scenario"),
        "intensity": ("traffic", "intensity"),
        "pedestrian_rate": ("traffic", "pedestrian_rate"),
        "reward": ("reward", "kind"),
        "lr": ("agent", "learning_rate"),
        "lr_schedule": ("agent", "learning_rate_schedule"),
        "sees": ("agent", "sees"),
        "gamma": ("agent", "discount_factor"),
        "epsilon_min": ("agent", "epsilon_min"),
        "episodes": ("train", "num_episodes"),
        "seed": ("train", "seed"),
        "eval_episodes": ("train", "eval_episodes"),
    }
    for arg, (section, field) in mapping.items():
        value = getattr(args, arg, None)
        if value is not None:
            updates[section][field] = value
    cfg = cfg.with_updates(**updates)
    if args.name:
        cfg = cfg.model_copy(update={"name": args.name})
    return cfg


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="rl-traffic", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="train a Q-learning agent headlessly")
    p_train.add_argument("--config", help="ExperimentConfig JSON (e.g. a saved run's config)")
    p_train.add_argument("--name")
    p_train.add_argument("--episodes", type=int)
    p_train.add_argument("--seed", type=int)
    p_train.add_argument("--junction", choices=list(JUNCTIONS))
    p_train.add_argument(
        "--max-green", type=int, help="the signal switches by itself after this many seconds"
    )
    p_train.add_argument("--scenario", choices=[s.value for s in Scenario])
    p_train.add_argument("--intensity", type=float, help="veh/s per approach")
    p_train.add_argument(
        "--pedestrian-rate", type=float, help="pedestrians/s per crossing (crossing only)"
    )
    p_train.add_argument("--reward", choices=[r.value for r in RewardKind])
    p_train.add_argument("--lr", type=float, help="learning rate (alpha)")
    p_train.add_argument(
        "--lr-schedule",
        choices=[s.value for s in LearningRateSchedule],
        help="keep alpha constant, or shrink it with the visits of each state-action pair",
    )
    p_train.add_argument(
        "--sees",
        choices=[s.value for s in Sight],
        help="which cars the agent can count: only halted ones, or all cars on the road",
    )
    p_train.add_argument("--gamma", type=float, help="discount factor (gamma) per second")
    p_train.add_argument("--epsilon-min", type=float)
    p_train.add_argument("--eval-episodes", type=int)
    p_train.add_argument("--out", default=str(DEFAULT_ROOT))
    p_train.add_argument("--no-save", action="store_true")
    p_train.add_argument("--quiet", action="store_true")

    p_eval = sub.add_parser("eval", help="evaluate a saved agent against the baselines")
    p_eval.add_argument("run")
    p_eval.add_argument("--episodes", type=int, default=20)
    p_eval.add_argument("--scenario", choices=[s.value for s in Scenario])
    p_eval.add_argument("--intensity", type=float)

    p_cmp = sub.add_parser("compare", help="compare saved runs")
    p_cmp.add_argument("runs", nargs="+")

    p_list = sub.add_parser("list", help="list saved runs")
    p_list.add_argument("--root", default=str(DEFAULT_ROOT))

    p_ui = sub.add_parser("ui", help="start the NiceGUI dashboard")
    p_ui.add_argument("--port", type=int, default=8080)
    p_ui.add_argument(
        "--host",
        default="127.0.0.1",
        help="address to listen on; 0.0.0.0 also lets other computers on the network connect",
    )
    p_ui.add_argument("--no-browser", action="store_true")

    args = parser.parse_args(argv)

    if args.command == "train":
        cfg = _config_from_args(args)
        run_training(cfg, out=None if args.no_save else Path(args.out), quiet=args.quiet)
    elif args.command == "eval":
        run = load_run(args.run)
        traffic = {}
        if args.scenario:
            traffic["scenario"] = args.scenario
        if args.intensity:
            traffic["intensity"] = args.intensity
        cfg = run.config.with_updates(traffic=traffic) if traffic else run.config
        agent = run.load_agent()
        rows = compare({agent.name: agent} | make_baselines(cfg), cfg, args.episodes)
        print(f"Run {run.name} - traffic: {cfg.traffic.scenario}, {cfg.traffic.intensity} veh/s")
        print(format_comparison(rows))
    elif args.command == "compare":
        df = pd.DataFrame([run_overview(load_run(r)) for r in args.runs])
        with pd.option_context("display.width", 200, "display.max_columns", 30):
            print(df.round(2).to_string(index=False))
    elif args.command == "list":
        runs = list_runs(args.root)
        if not runs:
            print(f"No runs in {args.root}")
        df = pd.DataFrame([run_overview(load_run(r)) for r in runs])
        if not df.empty:
            with pd.option_context("display.width", 200, "display.max_columns", 30):
                print(df.round(2).to_string(index=False))
    elif args.command == "ui":
        from rl_traffic_lab.ui.app import run as run_ui

        run_ui(port=args.port, show=not args.no_browser, host=args.host)
    return 0


if __name__ == "__main__":
    sys.exit(main())

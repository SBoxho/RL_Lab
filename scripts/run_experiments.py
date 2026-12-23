"""Reproduce the experiments reported in docs/RESULTS.md.

Every number in docs/RESULTS.md comes from this script. It trains Q-learning agents on
several training seeds, evaluates each greedily (no exploration, no learning) on the same
held-out traffic as the rule-based baselines, and writes:

    docs/results/<experiment>.csv      one row per (variant, training seed, eval episode)
    docs/results/summary.md            the aggregated tables

Usage (about 30 minutes on a laptop, all cores):

    uv run python scripts/run_experiments.py
    uv run python scripts/run_experiments.py --seeds 2 --episodes 5   # quick check
    uv run python scripts/run_experiments.py --only pedestrians      # some experiments only

The tables always cover every experiment: those that were not run again come from their CSV files.
"""

from __future__ import annotations

import argparse
import math
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from rl_traffic_lab.agents.baselines import make_baselines, webster_greens
from rl_traffic_lab.config import ExperimentConfig
from rl_traffic_lab.evaluation import ci95, evaluate
from rl_traffic_lab.training import make_agent, train

OUT = Path(__file__).resolve().parents[1] / "docs" / "results"
EVAL_SEED = 2026  # held-out traffic, shared by every controller and every training seed

METRICS = [
    "mean_wait",
    "p95_wait",
    "max_wait",
    "starvation",
    "throughput",
    "mean_queue",
    "mean_queue_ns",
    "mean_queue_ew",
    "switches_per_hour",
    "pedestrian_mean_wait",
    "pedestrian_max_wait",
    "second_light_wait",
]


@dataclass(frozen=True)
class Variant:
    experiment: str
    label: str
    updates: dict


SCENARIOS = ("balanced", "uneven", "rush_hour")
_SHRINKING = {"learning_rate": 0.5, "learning_rate_schedule": "visits"}
SIGHT_VARIANTS = {
    "halted cars, constant alpha (default)": {},
    "halted cars, shrinking alpha": _SHRINKING,
    "all cars, constant alpha": {"sees": "all_cars"},
    "all cars, shrinking alpha": {"sees": "all_cars"} | _SHRINKING,
}
LEFT_TURNS = {"sim": {"junction": "left_turns"}}
LEFT_VARIANTS = {
    f"{agent}, {episodes} episodes": {"agent": settings, "train": {"num_episodes": episodes}}
    for agent, settings in (
        ("default agent", SIGHT_VARIANTS["halted cars, constant alpha (default)"]),
        ("strongest agent", SIGHT_VARIANTS["all cars, shrinking alpha"]),
    )
    for episodes in (300, 1000)
}
# Chosen among 30, 45, 60 and 90 s on other traffic (seed 777) and other training seeds (100-119).
MAX_GREEN = {"sim": {"junction": "left_turns", "max_green": 45}}
T_JUNCTION = {"sim": {"junction": "t_junction"}}
# Pedestrians per second at the crossing: 72, 180 and 360 an hour.
PEDESTRIANS = {"low": 0.02, "medium": 0.05, "high": 0.10}
PEDESTRIAN_VARIANTS = {
    "strongest agent, congestion reward, w_p = 1": {"reward": {"w_pedestrian": 1.0}},
    "strongest agent, congestion reward, w_p = 3": {"reward": {"w_pedestrian": 3.0}},
    "strongest agent, throughput reward (ignores pedestrians)": {"reward": {"kind": "throughput"}},
    "strongest agent, congestion reward, w_p = 1, maximum green 45 s": {
        "reward": {"w_pedestrian": 1.0},
        "sim": {"junction": "pedestrian_crossing", "max_green": 45},
    },
}


LINKED = {"sim": {"junction": "linked_crossroads"}}
LINKED_VARIANTS = {
    "default agent": {"agent": SIGHT_VARIANTS["halted cars, constant alpha (default)"]},
    "strongest agent": {"agent": SIGHT_VARIANTS["all cars, shrinking alpha"]},
    "strongest agent, maximum green 45 s": {
        "agent": SIGHT_VARIANTS["all cars, shrinking alpha"],
        "sim": LINKED["sim"] | {"max_green": 45},
    },
}


def crossing(demand: str) -> dict:
    return {
        "sim": {"junction": "pedestrian_crossing"},
        "traffic": {"pedestrian_rate": PEDESTRIANS[demand]},
    }


def variants() -> list[Variant]:
    v: list[Variant] = []
    # 1. Default setting: balanced traffic, congestion reward.
    v.append(Variant("balanced", "Q-learning (congestion reward)", {}))
    # 2. Reward design under uneven traffic (NS gets 3x the EW demand).
    for kind in ("congestion", "throughput", "balanced"):
        v.append(
            Variant(
                "uneven_rewards",
                f"Q-learning ({kind} reward)",
                {"traffic": {"scenario": "uneven"}, "reward": {"kind": kind}},
            )
        )
    # 3. Non-stationary demand.
    v.append(
        Variant(
            "rush_hour", "Q-learning (congestion reward)", {"traffic": {"scenario": "rush_hour"}}
        )
    )
    # 4. Exploration schedules on balanced traffic.
    v.append(Variant("exploration", "linear decay over 60 % (default)", {}))
    v.append(
        Variant("exploration", "fast decay over 10 %", {"agent": {"epsilon_decay_fraction": 0.1}})
    )
    v.append(
        Variant(
            "exploration",
            "constant eps = 0.3",
            {"agent": {"epsilon_start": 0.3, "epsilon_min": 0.3}},
        )
    )
    v.append(
        Variant(
            "exploration",
            "no exploration (eps = 0)",
            {"agent": {"epsilon_start": 0.0, "epsilon_min": 0.0}},
        )
    )
    v.append(
        Variant(
            "exploration",
            "no exploration, pessimistic q_init = -50",
            {"agent": {"epsilon_start": 0.0, "epsilon_min": 0.0, "q_init": -50.0}},
        )
    )
    # 5. What the agent can see, with a constant and a shrinking learning rate.
    for scenario in SCENARIOS:
        for label, agent in SIGHT_VARIANTS.items():
            v.append(
                Variant(
                    f"sight_{scenario}", label, {"traffic": {"scenario": scenario}, "agent": agent}
                )
            )
    # 6. Left-turn lanes with a third phase: nine times as many states, so also train longer.
    for scenario in SCENARIOS:
        for label, updates in LEFT_VARIANTS.items():
            v.append(
                Variant(
                    f"left_turns_{scenario}",
                    label,
                    LEFT_TURNS | {"traffic": {"scenario": scenario}} | updates,
                )
            )
    # 7. The same junction, with a signal that ends every green after 45 s.
    for scenario in SCENARIOS:
        for label, updates in LEFT_VARIANTS.items():
            if updates["train"]["num_episodes"] == 1000:
                v.append(
                    Variant(
                        f"max_green_{scenario}",
                        label,
                        MAX_GREEN | {"traffic": {"scenario": scenario}} | updates,
                    )
                )
    # 8. The T-junction, without and with the same limit (it was not tuned again).
    for scenario in SCENARIOS:
        for label, updates in LEFT_VARIANTS.items():
            if updates["train"]["num_episodes"] == 1000:
                for suffix, sim in (("", {}), (", maximum green 45 s", {"max_green": 45})):
                    v.append(
                        Variant(
                            f"t_junction_{scenario}",
                            label + suffix,
                            {
                                "sim": T_JUNCTION["sim"] | sim,
                                "traffic": {"scenario": scenario},
                            }
                            | updates,
                        )
                    )
    # 9. The pedestrian crossing, for three numbers of pedestrians and three rewards.
    for demand in PEDESTRIANS:
        for label, updates in PEDESTRIAN_VARIANTS.items():
            agent = {"agent": SIGHT_VARIANTS["all cars, shrinking alpha"]}
            v.append(Variant(f"pedestrians_{demand}", label, crossing(demand) | agent | updates))
    # 10. Two linked crossroads. One Q-table runs both lights.
    for scenario in SCENARIOS:
        for label, updates in LINKED_VARIANTS.items():
            traffic = {"traffic": {"scenario": scenario}}
            v.append(Variant(f"linked_{scenario}", label, LINKED | traffic | updates))
    return v


BASELINE_SCENARIOS = {
    "balanced": {},
    "uneven_rewards": {"traffic": {"scenario": "uneven"}},
    "rush_hour": {"traffic": {"scenario": "rush_hour"}},
    "exploration": {},
}
BASELINE_SCENARIOS |= {f"sight_{s}": {"traffic": {"scenario": s}} for s in SCENARIOS}
BASELINE_SCENARIOS |= {
    f"left_turns_{s}": LEFT_TURNS | {"traffic": {"scenario": s}} for s in SCENARIOS
}
BASELINE_SCENARIOS |= {
    f"max_green_{s}": MAX_GREEN | {"traffic": {"scenario": s}} for s in SCENARIOS
}
BASELINE_SCENARIOS |= {
    f"t_junction_{s}": T_JUNCTION | {"traffic": {"scenario": s}} for s in SCENARIOS
}
BASELINE_SCENARIOS |= {f"pedestrians_{d}": crossing(d) for d in PEDESTRIANS}
BASELINE_SCENARIOS |= {f"linked_{s}": LINKED | {"traffic": {"scenario": s}} for s in SCENARIOS}


def _rows(experiment, label, seed, metrics_list, extra=None) -> list[dict]:
    rows = []
    for j, m in enumerate(metrics_list):
        d = m.as_dict()
        row = {"experiment": experiment, "variant": label, "train_seed": seed, "eval_episode": j}
        row |= {k: d.get(k) for k in METRICS}  # not every junction has an East-West phase
        row |= extra or {}
        rows.append(row)
    return rows


def run_q(job: tuple[Variant, int, int, int]) -> list[dict]:
    variant, seed, num_episodes, eval_episodes = job
    train_cfg = {"seed": seed, "num_episodes": num_episodes} | variant.updates.get("train", {})
    cfg = ExperimentConfig().with_updates(**variant.updates | {"train": train_cfg})
    agent = train(cfg).agent
    extra = {"states_visited": int(np.sum(agent.visits.sum(axis=1) > 0))}
    metrics = evaluate(agent, cfg, eval_episodes, seed=EVAL_SEED)
    return _rows(variant.experiment, variant.label, seed, metrics, extra)


def run_baselines(experiment: str, eval_episodes: int) -> list[dict]:
    cfg = ExperimentConfig().with_updates(**BASELINE_SCENARIOS[experiment])
    rows = []
    controllers = make_baselines(cfg)
    if not experiment.startswith("sight_"):  # those would repeat the same rows
        # An empty Q-table: every choice is a tie, which is broken at random.
        controllers["Q-learning, untrained"] = make_agent(cfg)
    for label, ctrl in controllers.items():
        rows += _rows(experiment, label, -1, evaluate(ctrl, cfg, eval_episodes, seed=EVAL_SEED))
    return rows


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """Mean over eval episodes per training seed, then mean +/- 95 % CI across seeds.

    For the deterministic baselines (one 'seed') the CI is across evaluation episodes.
    """
    out = []
    for (exp, variant), g in df.groupby(["experiment", "variant"], sort=False):
        per_seed = g.groupby("train_seed")[METRICS].mean()
        unit = per_seed if len(per_seed) > 1 else g[METRICS]
        n = len(unit)
        row = {"experiment": exp, "variant": variant, "n": n}
        for k in METRICS:
            mean = unit[k].mean()
            ci = ci95(float(unit[k].std(ddof=1)), n)
            row[k] = mean
            row[f"{k}_ci95"] = ci
        if "states_visited" in g and g["states_visited"].notna().any():
            row["states_visited"] = g.groupby("train_seed")["states_visited"].first().mean()
        out.append(row)
    return pd.DataFrame(out)


def load_results() -> pd.DataFrame:
    """Every experiment from its CSV file, in the order in which they are defined."""
    files = [OUT / f"{experiment}.csv" for experiment in BASELINE_SCENARIOS]
    df = pd.concat([pd.read_csv(f) for f in files if f.exists()], ignore_index=True)
    return df.reindex(columns=list(dict.fromkeys([*df.columns, *METRICS])))


def to_markdown(summary: pd.DataFrame, experiment: str, cols: list[str]) -> str:
    s = summary[summary["experiment"] == experiment]
    head = "| Controller | " + " | ".join(cols) + " |"
    sep = "|---|" + "---:|" * len(cols)
    lines = [head, sep]
    for _, r in s.iterrows():
        cells = [f"{r[c]:.1f} ± {r[f'{c}_ci95']:.1f}" for c in cols]
        lines.append(f"| {r['variant']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seeds", type=int, default=20, help="training seeds per variant")
    p.add_argument("--train-episodes", type=int, default=300)
    p.add_argument("--episodes", type=int, default=20, help="evaluation episodes")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument(
        "--only",
        metavar="PREFIX",
        help="run only the experiments whose name starts with PREFIX",
    )
    args = p.parse_args()
    only = args.only or ""

    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [
        (v, s, args.train_episodes, args.episodes)
        for v in variants()
        if v.experiment.startswith(only)
        for s in range(args.seeds)
    ]
    t0 = time.perf_counter()
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, result in enumerate(pool.map(run_q, jobs), 1):
            rows += result
            print(
                f"[{i}/{len(jobs)}] {result[0]['experiment']}: {result[0]['variant']}", flush=True
            )
    for exp in BASELINE_SCENARIOS:
        if exp.startswith(only):
            rows += run_baselines(exp, args.episodes)
    print(f"done in {time.perf_counter() - t0:.0f}s")

    df = pd.DataFrame(rows)
    for exp, g in df.groupby("experiment"):
        g = g.dropna(axis="columns", how="all")
        g.to_csv(OUT / f"{exp}.csv", index=False, float_format="%.3f")
    summary = summarise(load_results())

    cols_main = [
        "mean_wait",
        "p95_wait",
        "max_wait",
        "starvation",
        "throughput",
        "switches_per_hour",
    ]
    cols_uneven = [
        "mean_wait",
        "max_wait",
        "starvation",
        "throughput",
        "mean_queue_ns",
        "mean_queue_ew",
    ]
    cols_walk = [
        "mean_wait",
        "max_wait",
        "pedestrian_mean_wait",
        "pedestrian_max_wait",
        "throughput",
        "switches_per_hour",
    ]
    cols_linked = [
        "mean_wait",
        "second_light_wait",
        "p95_wait",
        "max_wait",
        "throughput",
        "switches_per_hour",
    ]
    sections = [
        ("Balanced traffic", "balanced", cols_main),
        ("Uneven traffic: reward design", "uneven_rewards", cols_uneven),
        ("Rush hour", "rush_hour", cols_main),
        ("Exploration schedules (balanced traffic)", "exploration", cols_main),
        *((f"What the agent sees ({s})", f"sight_{s}", cols_main) for s in SCENARIOS),
        *((f"Left-turn lanes ({s})", f"left_turns_{s}", cols_main) for s in SCENARIOS),
        *(
            (f"Left-turn lanes, maximum green 45 s ({s})", f"max_green_{s}", cols_main)
            for s in SCENARIOS
        ),
        *((f"T-junction ({s})", f"t_junction_{s}", cols_main) for s in SCENARIOS),
        *(
            (
                f"Pedestrian crossing, {d} demand ({PEDESTRIANS[d]:g} pedestrians/s)",
                f"pedestrians_{d}",
                cols_walk,
            )
            for d in PEDESTRIANS
        ),
        *((f"Two linked crossroads ({s})", f"linked_{s}", cols_linked) for s in SCENARIOS),
    ]
    sections = [section for section in sections if (OUT / f"{section[1]}.csv").exists()]
    md = [
        "# Generated results",
        "",
        f"Generated by `scripts/run_experiments.py` ({args.seeds} training seeds x "
        f"{args.train_episodes} episodes unless stated; {args.episodes} greedy evaluation episodes "
        f"on held-out traffic seed {EVAL_SEED}). Q-learning rows: mean ± 95 % CI across training "
        "seeds. Baseline rows: mean ± 95 % CI across evaluation episodes. CIs use Student-t."
        " Metric names are defined in docs/RESULTS.md.",
    ]
    md += [
        "",
        "Green times of the Webster plan (in the order of the light phases, s), from the true "
        "average demand:",
        "",
    ]
    three_phases = [f"{j}_{s}" for j in ("left_turns", "t_junction") for s in SCENARIOS]
    linked = [f"linked_{s}" for s in SCENARIOS]
    for exp in (
        "balanced",
        "uneven_rewards",
        "rush_hour",
        *three_phases,
        "pedestrians_medium",
        *linked,
    ):
        greens = webster_greens(ExperimentConfig().with_updates(**BASELINE_SCENARIOS[exp]))
        md.append(f"- {exp}: {' / '.join(map(str, greens))}")
    for title, exp, cols in sections:
        md += ["", f"## {title}", "", to_markdown(summary, exp, cols)]
    for exp, n_states in (
        ("exploration", 216),
        ("left_turns_balanced", 1944),
        ("t_junction_balanced", 1944),
    ):
        expl = summary[summary["experiment"] == exp]
        md += ["", f"States visited during training ({exp}, of {n_states}):", ""]
        md += [
            f"- {r['variant']}: {r['states_visited']:.0f}"
            for _, r in expl.iterrows()
            if not math.isnan(r.get("states_visited", math.nan))
        ]
    (OUT / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    for title, exp, cols in sections:
        if exp.startswith(only):
            table = f"\n## {title}\n\n{to_markdown(summary, exp, cols)}"
            print(table.encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()

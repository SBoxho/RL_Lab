"""Saving, loading and comparing experiment runs. Plain files, no database.

Layout of one run::

    experiments/20261218-213000_my-run_s42/
        config.json       full ExperimentConfig (enough to reproduce the run)
        meta.json         timestamps, git commit, package versions, notes
        episodes.csv      one row per training episode
        evals.csv         periodic greedy evaluations during training
        comparison.csv    final evaluation of the agent and baselines (per episode)
        agent.npz         Q-table, visit counts, ε, agent configuration
        checkpoints.npz   the same agent at earlier stages of its training
"""

from __future__ import annotations

import json
import platform
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from importlib import metadata
from pathlib import Path

import pandas as pd

from rl_traffic_lab.agents.q_learning import QLearningAgent
from rl_traffic_lab.config import ExperimentConfig
from rl_traffic_lab.evaluation import COMPARISON_METRICS, OPTIONAL_METRICS, t_critical_95
from rl_traffic_lab.replay import Checkpoint, load_checkpoints, save_checkpoints

DEFAULT_ROOT = Path("experiments")


def eval_summary_to_row(episode: int, summary: dict) -> dict:
    """Flatten a summarize() dict into one CSV row: <metric>, <metric>_ci95."""
    row: dict = {"episode": episode}
    for key, stats in summary.items():
        row[key] = stats["mean"]
        row[f"{key}_ci95"] = stats["ci95"]
    return row


def collect_meta() -> dict:
    def git(*args: str) -> str | None:
        try:
            out = subprocess.run(
                ["git", *args], capture_output=True, text=True, timeout=5, check=True
            )
            return out.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    versions = {}
    for pkg in ("rl-traffic-lab", "numpy", "pandas", "pydantic", "nicegui"):
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = None
    status = git("status", "--porcelain")
    return {
        "created": datetime.now().isoformat(timespec="seconds"),
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(status) if status is not None else None,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "versions": versions,
    }


def slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-").lower() or "run"


def save_run(
    cfg: ExperimentConfig,
    agent: QLearningAgent,
    episode_rows: list[dict],
    eval_rows: list[dict] | None = None,
    comparison_rows: list[dict] | None = None,
    *,
    root: str | Path = DEFAULT_ROOT,
    notes: str = "",
    extra_meta: dict | None = None,
    checkpoints: list[Checkpoint] | None = None,
) -> Path:
    """Write a run to ``root/<timestamp>_<name>_s<seed>/`` and return the folder."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    base = Path(root) / f"{stamp}_{slug(cfg.name)}_s{cfg.train.seed}"
    path, k = base, 1
    while path.exists():
        k += 1
        path = base.with_name(f"{base.name}-{k}")
    path.mkdir(parents=True)
    (path / "config.json").write_text(cfg.model_dump_json(indent=2), encoding="utf-8")
    meta = collect_meta() | {"notes": notes, "episodes_trained": agent.episodes_trained}
    meta |= extra_meta or {}
    (path / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    pd.DataFrame(episode_rows).to_csv(path / "episodes.csv", index=False)
    if eval_rows:
        pd.DataFrame(eval_rows).to_csv(path / "evals.csv", index=False)
    if comparison_rows:
        pd.DataFrame(comparison_rows).to_csv(path / "comparison.csv", index=False)
    agent.save(path / "agent.npz")
    if checkpoints:
        save_checkpoints(path / "checkpoints.npz", checkpoints)
    return path


@dataclass
class LoadedRun:
    path: Path
    config: ExperimentConfig
    meta: dict
    episodes: pd.DataFrame
    evals: pd.DataFrame
    comparison: pd.DataFrame

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def agent_name(self) -> str:
        """The name its owner gave the agent ("" if it has none)."""
        return agent_look(self.meta)[0]

    @property
    def agent_color(self) -> int | None:
        return agent_look(self.meta)[1]

    def load_agent(self) -> QLearningAgent:
        return QLearningAgent.load(self.path / "agent.npz")

    def load_checkpoints(self) -> list[Checkpoint]:
        """Earlier stages of the agent. Empty for runs from before they were kept."""
        path = self.path / "checkpoints.npz"
        return load_checkpoints(path) if path.exists() else []


def agent_look(meta: dict) -> tuple[str, int | None]:
    """The agent's own name and colour slot (0 to 7) from meta.json. Older runs have neither."""
    look = meta.get("agent")
    look = look if isinstance(look, dict) else {}
    name, color = look.get("name"), look.get("color")
    return (
        name if isinstance(name, str) else "",
        color if type(color) is int and 0 <= color <= 7 else None,
    )


def read_meta(path: str | Path) -> dict:
    """meta.json of a run folder, or {} if it cannot be read."""
    try:
        meta = json.loads((Path(path) / "meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return meta if isinstance(meta, dict) else {}


def load_run(path: str | Path) -> LoadedRun:
    path = Path(path)
    if not (path / "config.json").exists():
        raise FileNotFoundError(f"{path} is not an experiment folder (no config.json)")

    def csv(name: str) -> pd.DataFrame:
        f = path / name
        try:
            return pd.read_csv(f) if f.exists() else pd.DataFrame()
        except pd.errors.EmptyDataError:  # saved before the first training episode
            return pd.DataFrame()

    return LoadedRun(
        path=path,
        config=ExperimentConfig.model_validate_json(
            (path / "config.json").read_text(encoding="utf-8")
        ),
        meta=json.loads((path / "meta.json").read_text(encoding="utf-8")),
        episodes=csv("episodes.csv"),
        evals=csv("evals.csv"),
        comparison=csv("comparison.csv"),
    )


def list_runs(root: str | Path = DEFAULT_ROOT) -> list[Path]:
    root = Path(root)
    if not root.exists():
        return []
    return sorted(
        (p for p in root.iterdir() if (p / "config.json").exists()),
        key=lambda p: p.name,
        reverse=True,
    )


def comparison_summary(comparison: pd.DataFrame) -> pd.DataFrame:
    """Mean ± 95 % CI per controller for the comparison metrics."""
    if comparison.empty:
        return pd.DataFrame()
    grouped = comparison.groupby("controller", sort=False)
    n = grouped.size()
    out = {}
    keys = list(COMPARISON_METRICS)
    keys += [k for k in OPTIONAL_METRICS if k in comparison and comparison[k].notna().any()]
    for key in keys:
        out[key] = grouped[key].mean()
        t = n.map(t_critical_95)
        out[f"{key}_ci95"] = t * grouped[key].std(ddof=1).fillna(0.0) / n.pow(0.5)
    df = pd.DataFrame(out)
    df.insert(0, "episodes", n)
    return df


def run_overview(run: LoadedRun) -> dict:
    """A one-line summary used by the run list and comparison views."""
    cfg = run.config
    row = {
        "run": run.name,
        "name": cfg.name,
        "agent": run.agent_name,
        "scenario": str(cfg.traffic.scenario),
        "intensity": cfg.traffic.intensity,
        "reward": str(cfg.reward.kind),
        "sees": str(cfg.agent.sees),
        "alpha": cfg.agent.learning_rate,
        "alpha_schedule": str(cfg.agent.learning_rate_schedule),
        "gamma": cfg.agent.discount_factor,
        "eps_min": cfg.agent.epsilon_min,
        "episodes": len(run.episodes),
        "seed": cfg.train.seed,
    }
    summary = comparison_summary(run.comparison)
    if not summary.empty and "Q-learning" in summary.index:
        q = summary.loc["Q-learning"]
        row |= {
            "mean_wait": q["mean_wait"],
            "p95_wait": q["p95_wait"],
            "throughput": q["throughput"],
            "starvation": q["starvation"],
        }
    return row

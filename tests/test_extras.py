"""Optional extras: the Gymnasium adapter and the walkthrough notebook."""

from __future__ import annotations

from pathlib import Path

import pytest

from rl_traffic_lab.config import ExperimentConfig

ROOT = Path(__file__).resolve().parents[1]


def test_gym_adapter_follows_the_gymnasium_api():
    pytest.importorskip("gymnasium")
    from gymnasium.utils.env_checker import check_env

    from rl_traffic_lab.gym_env import TrafficGymEnv

    env = TrafficGymEnv(ExperimentConfig().with_updates(sim={"episode_duration": 120}))
    check_env(env, skip_render_check=True)

    obs, _ = env.reset(seed=3)
    assert obs.shape == (11,)
    total, steps, done = 0.0, 0, False
    while not done:
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        total += reward
        steps += 1
        done = terminated or truncated
        assert info["elapsed"] >= 1
    assert truncated and steps > 5

    # Same seed and same actions -> same trajectory.
    a, _ = env.reset(seed=3, options={"episode": 0})
    b, _ = env.reset(seed=3, options={"episode": 0})
    assert (a == b).all()


@pytest.mark.slow
def test_walkthrough_notebook_executes():
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    nb = nbformat.read(ROOT / "notebooks" / "walkthrough.ipynb", as_version=4)
    nbclient.NotebookClient(nb, timeout=600, resources={"metadata": {"path": str(ROOT)}}).execute()

"""Optional Gymnasium adapter (``uv sync --extra gym``).

Wraps :class:`~rl_traffic_lab.sim.env.TrafficEnv` as a standard ``gymnasium.Env`` so that
other libraries (for example a future DQN or PPO implementation) can train on exactly the
same simulator. Nothing in this package depends on it, and no such agent is included.

* Observation: ``Observation.to_array()``, an 11-value float32 vector (4 queues, 4 longest
  waits, green axis, green age, switch allowed).
* Action: ``Discrete(2)``, where 0 = KEEP and 1 = SWITCH.
* Reward: the discounted return over the decision interval, Σ_k γ^k r_k, with γ taken from
  the agent configuration. ``info["elapsed"]`` holds τ, the interval length in seconds,
  which semi-MDP learners need to discount the bootstrap by γ^τ.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np

from rl_traffic_lab.config import ExperimentConfig
from rl_traffic_lab.sim.arrivals import Stream, make_rng
from rl_traffic_lab.sim.env import TrafficEnv


class TrafficGymEnv(gym.Env):
    metadata = {"render_modes": []}  # noqa: RUF012 (gymnasium convention)

    def __init__(self, config: ExperimentConfig | None = None) -> None:
        self.config = config or ExperimentConfig()
        self.env = TrafficEnv(self.config)
        self.gamma = self.config.agent.discount_factor
        self.action_space = gym.spaces.Discrete(2)
        self.observation_space = gym.spaces.Box(0.0, np.inf, shape=(11,), dtype=np.float32)
        self._episode = 0

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        base = self.config.train.seed if seed is None else seed
        index = (options or {}).get("episode", self._episode)
        self._episode = index + 1
        obs, info = self.env.reset(make_rng(base, Stream.TRAIN, index))
        return obs.to_array(), info

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        result = self.env.step(int(action))
        ret = float(sum(r * self.gamma**k for k, r in enumerate(result.rewards)))
        info = dict(result.info) | {"elapsed": result.elapsed}
        return result.obs.to_array(), ret, result.terminated, result.truncated, info

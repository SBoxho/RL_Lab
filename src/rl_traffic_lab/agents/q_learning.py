"""Tabular Q-learning, implemented with NumPy in a few readable lines.

Update rule for the semi-MDP (decisions are τ simulated seconds apart):

    G       = Σ_{k=0}^{τ-1} γ^k · r_{t+k}
    target  = G + γ^τ · max_a' Q(s', a')        (no bootstrap if terminated)
    Q(s,a) ← Q(s,a) + α · (target − Q(s,a))

α is constant, or shrinks as 1 / n^ω with the n-th update of the same (s, a). A shrinking α
first learns fast and then averages over many noisy outcomes instead of chasing the last few.

With τ = 1 this is exactly the textbook update
Q(s,a) ← Q(s,a) + α[r + γ·max_a' Q(s',a') − Q(s,a)].

Episodes end by a *time limit*, which is a truncation, not a terminal state.
Truncated transitions therefore still bootstrap (Pardo et al., 2018).
The limit can fall between two decision points (during yellow, for example). The last
update then bootstraps from a state in which no choice was available. This is an
approximation that affects at most one update per episode.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from rl_traffic_lab.agents.base import Decision, DecisionRecord
from rl_traffic_lab.agents.encoders import TabularEncoder
from rl_traffic_lab.config import AgentConfig, EpsilonSchedule, LearningRateSchedule, Sight
from rl_traffic_lab.junction import CROSSROADS, JUNCTIONS, Junction
from rl_traffic_lab.sim.env import Action, Observation, StepResult

N_ACTIONS = len(Action)
UNVISITED = -1


def epsilon_for_episode(cfg: AgentConfig, episode: int, num_episodes: int) -> float:
    """Exploration rate to use during training episode ``episode`` (0-based)."""
    if cfg.epsilon_schedule is EpsilonSchedule.LINEAR:
        horizon = max(1.0, cfg.epsilon_decay_fraction * num_episodes)
        frac = min(1.0, episode / horizon)
        eps = cfg.epsilon_start + frac * (cfg.epsilon_min - cfg.epsilon_start)
    else:
        eps = cfg.epsilon_start * cfg.epsilon_decay**episode
    return float(max(cfg.epsilon_min, eps))


class QLearningAgent:
    """ε-greedy tabular Q-learning over :class:`TabularEncoder` states."""

    name = "Q-learning"

    def __init__(
        self,
        cfg: AgentConfig,
        rng: np.random.Generator | None = None,
        num_episodes: int = 300,
        junction: Junction = CROSSROADS,
    ) -> None:
        self.cfg = cfg
        self.junction = junction
        self.encoder = TabularEncoder(cfg, junction)
        self.rng = rng if rng is not None else np.random.default_rng()
        self.num_episodes = num_episodes
        self.q = np.full((self.encoder.n_states, N_ACTIONS), cfg.q_init, dtype=float)
        self.visits = np.zeros((self.encoder.n_states, N_ACTIONS), dtype=np.int64)
        self.epsilon = cfg.epsilon_start
        self.episodes_trained = 0
        self.updates = 0
        # Ties between equal Q-values (e.g. never-visited states) are broken at random.
        # During greedy evaluation a separate, per-episode seeded generator is used so
        # that evaluation stays reproducible and never consumes the exploration stream.
        self._tie_rng = np.random.default_rng(0)

    @property
    def sees(self) -> Sight:
        return self.cfg.sees

    # ------------------------------------------------------------------ acting
    def begin_episode(self, episode: int | None = None) -> None:
        """Called before every episode: reseeds the evaluation tie-breaker."""
        self._tie_rng = np.random.default_rng([12345, 0 if episode is None else episode])

    def start_training_episode(self, episode: int | None = None) -> None:
        """Set ε for the given training episode (defaults to the next one)."""
        ep = self.episodes_trained if episode is None else episode
        self.epsilon = epsilon_for_episode(self.cfg, ep, self.num_episodes)

    def act(self, obs: Observation, explore: bool = True) -> Decision:
        s = self.encoder.encode(obs)
        q = self.q[s]
        if explore and self.rng.random() < self.epsilon:
            action, explored = int(self.rng.integers(N_ACTIONS)), True
        else:
            action, explored = self._greedy(q, self.rng if explore else self._tie_rng), False
        return Decision(
            action=Action(action),
            explored=explored,
            state=s,
            q_values=tuple(float(v) for v in q),
            epsilon=self.epsilon if explore else 0.0,
        )

    @staticmethod
    def _greedy(q: np.ndarray, rng: np.random.Generator) -> int:
        best = np.flatnonzero(q == q.max())
        return int(best[0]) if len(best) == 1 else int(rng.choice(best))

    # ------------------------------------------------------------------ learning
    def discounted_return(self, rewards: tuple[float, ...]) -> float:
        gamma = self.cfg.discount_factor
        return float(sum(r * gamma**k for k, r in enumerate(rewards)))

    def learning_rate(self, state: int, action: int) -> float:
        """α for the next update of Q(state, action)."""
        c = self.cfg
        if c.learning_rate_schedule is LearningRateSchedule.CONSTANT:
            return c.learning_rate
        n = int(self.visits[state, action]) + 1
        return max(c.learning_rate_min, min(c.learning_rate, n**-c.learning_rate_decay))

    def learn(self, obs: Observation, decision: Decision, result: StepResult) -> DecisionRecord:
        gamma = self.cfg.discount_factor
        s = decision.state if decision.state is not None else self.encoder.encode(obs)
        a = int(decision.action)
        alpha = self.learning_rate(s, a)
        s_next = self.encoder.encode(result.obs)
        tau = result.elapsed

        G = self.discounted_return(result.rewards)
        bootstrap = 0.0 if result.terminated else gamma**tau * float(self.q[s_next].max())
        target = G + bootstrap
        q_before = tuple(float(v) for v in self.q[s])
        td_error = target - self.q[s, a]
        self.q[s, a] += alpha * td_error
        self.visits[s, a] += 1
        self.updates += 1

        return DecisionRecord(
            time=obs.time,
            state=s,
            state_label=self.encoder.describe(s),
            sees=self.sees,
            counts=self.encoder.counts(obs),
            q_before=q_before,
            action=a,
            explored=decision.explored,
            epsilon=decision.epsilon,
            reward_sum=result.reward,
            discounted_return=G,
            elapsed=tau,
            next_state=s_next,
            next_state_label=self.encoder.describe(s_next),
            next_q=tuple(float(v) for v in self.q[s_next]),
            bootstrap=bootstrap,
            td_target=target,
            td_error=float(td_error),
            q_after=tuple(float(v) for v in self.q[s]),
            learning_rate=alpha,
            discount_factor=gamma,
            terminated=result.terminated,
            truncated=result.truncated,
        )

    def end_episode(self) -> None:
        self.episodes_trained += 1

    # ------------------------------------------------------------------ inspection
    def greedy_policy(self) -> np.ndarray:
        """argmax_a Q(s, a) per state, or UNVISITED (-1) if the state was never updated."""
        policy = self.q.argmax(axis=1)
        policy[self.visits.sum(axis=1) == 0] = UNVISITED
        return policy

    def snapshot(self) -> dict:
        """Copies of the learnable state (safe to hand to another thread/process)."""
        return {
            "q": self.q.copy(),
            "visits": self.visits.copy(),
            "epsilon": self.epsilon,
            "episodes_trained": self.episodes_trained,
            "updates": self.updates,
            "rng_state": self.rng.bit_generator.state,
        }

    def load_snapshot(self, snap: dict) -> None:
        if snap["q"].shape != self.q.shape:
            raise ValueError(f"Q-table shape {snap['q'].shape} does not match {self.q.shape}")
        self.q = np.array(snap["q"], dtype=float)
        self.visits = np.array(snap["visits"], dtype=np.int64)
        self.epsilon = float(snap["epsilon"])
        self.episodes_trained = int(snap["episodes_trained"])
        self.updates = int(snap.get("updates", 0))
        if snap.get("rng_state") is not None:
            self.rng.bit_generator.state = snap["rng_state"]

    # ------------------------------------------------------------------ persistence
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        snap = self.snapshot()
        np.savez_compressed(
            path,
            q=snap["q"],
            visits=snap["visits"],
            meta=np.array(
                json.dumps(
                    {
                        "epsilon": snap["epsilon"],
                        "episodes_trained": snap["episodes_trained"],
                        "updates": snap["updates"],
                        "num_episodes": self.num_episodes,
                        "junction": self.junction.name,
                        "agent_config": self.cfg.model_dump(mode="json"),
                        # Python ints have no size limit, so the 128-bit state survives JSON.
                        "rng_state": snap["rng_state"],
                    }
                )
            ),
        )
        return path

    @classmethod
    def load(cls, path: str | Path, rng: np.random.Generator | None = None) -> QLearningAgent:
        with np.load(Path(path), allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            agent = cls(
                AgentConfig.model_validate(meta["agent_config"]),
                rng=rng,
                num_episodes=meta["num_episodes"],
                # Files from before there was a choice do not name their junction.
                junction=JUNCTIONS[meta.get("junction", CROSSROADS.name)],
            )
            agent.load_snapshot(
                {
                    "q": data["q"],
                    "visits": data["visits"],
                    "epsilon": meta["epsilon"],
                    "episodes_trained": meta["episodes_trained"],
                    "updates": meta["updates"],
                    # Absent in older files. A caller's own generator is left alone.
                    "rng_state": meta.get("rng_state") if rng is None else None,
                }
            )
        return agent

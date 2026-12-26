"""Central, documented configuration for RL Traffic Lab.

Every tunable number in the project lives here. The configuration is a tree of
immutable pydantic models so that an experiment is fully described by one JSON
file (``ExperimentConfig.model_dump_json()``) and can be reproduced exactly.

Units: distances in metres, speeds in m/s, time in simulation seconds.
One simulation step is one second.

Sections
--------
TrafficConfig  - how many vehicles arrive and when (scenario, intensity)
SimConfig      - road geometry, vehicle dynamics, signal timing, episode length
RewardConfig   - which reward function the agent optimises, and its weights
AgentConfig    - Q-learning hyperparameters and the state discretisation
TrainConfig    - number of episodes, seeds, evaluation schedule

All of these require restarting training when changed. Settings that may be
changed safely while watching (playback speed, rendering) belong to the UI
and are *not* part of an experiment.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from rl_traffic_lab.junction import CROSSROADS, JUNCTIONS, Junction


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# --------------------------------------------------------------------------- #
# Traffic demand
# --------------------------------------------------------------------------- #
class Scenario(StrEnum):
    BALANCED = "balanced"  # same arrival rate on all four approaches
    UNEVEN = "uneven"  # the main road carries much more traffic
    RUSH_HOUR = "rush_hour"  # demand on the main road peaks in the middle of the episode
    DRAWN = "drawn"  # demand on both roads follows curves drawn by hand


MAX_DRAWN = 4.0  # the highest point of a drawn curve, as a multiple of intensity


class TrafficConfig(_Frozen):
    scenario: Scenario = Scenario.BALANCED
    intensity: float = Field(
        0.12,
        gt=0.0,
        le=0.5,
        description="Base arrival rate per approach in vehicles/second "
        "(0.12 veh/s = 432 veh/h). One lane saturates at about 0.5 veh/s.",
    )
    uneven_ratio: float = Field(
        3.0,
        ge=1.0,
        le=10.0,
        description="UNEVEN only: ratio between the arrival rates of the main and side roads. "
        "Total demand is preserved.",
    )
    pedestrian_rate: float = Field(
        0.05,
        ge=0.0,
        le=0.5,
        description="Pedestrians arriving at each crossing per second (0.05/s = 180/h). "
        "Only junctions with a pedestrian crossing use it.",
    )
    rush_peak_multiplier: float = Field(
        2.2,
        ge=1.0,
        le=4.0,
        description="RUSH_HOUR only: main-road rate at the peak, as a multiple of intensity.",
    )
    rush_peak_width: float = Field(
        0.18,
        gt=0.0,
        le=1.0,
        description="RUSH_HOUR only: width (std. dev.) of the Gaussian peak as a fraction "
        "of the episode duration.",
    )
    main_curve: tuple[float, ...] = Field(
        (0.4, 0.6, 1.3, 2.4, 1.6, 0.8, 0.7, 0.8, 1.6, 2.4, 1.3, 0.6, 0.4),
        min_length=2,
        max_length=61,
        description="DRAWN only: main-road rate over the episode, as multiples of intensity. "
        "The points are evenly spaced from the start to the end, with straight lines between "
        "them. The default has two rush hours.",
    )
    side_curve: tuple[float, ...] = Field(
        (0.6,) * 13,
        min_length=2,
        max_length=61,
        description="DRAWN only: the same for the side road.",
    )

    @field_validator("main_curve", "side_curve")
    @classmethod
    def _within_the_drawing(cls, curve: tuple[float, ...]) -> tuple[float, ...]:
        if not all(0 <= y <= MAX_DRAWN for y in curve):  # also refuses NaN
            raise ValueError(f"every point must be between 0 and {MAX_DRAWN:g}")
        return curve

    @field_validator("main_curve")
    @classmethod
    def _some_traffic(cls, curve: tuple[float, ...]) -> tuple[float, ...]:
        if max(curve) == 0:
            raise ValueError("the main road needs some cars")
        return curve


# --------------------------------------------------------------------------- #
# Simulation
# --------------------------------------------------------------------------- #
class SimConfig(_Frozen):
    # Episode --------------------------------------------------------------
    episode_duration: int = Field(600, ge=60, le=7200, description="Seconds per episode.")

    # Signal timing (safety rules enforced by the simulator) --------------
    min_green: int = Field(10, ge=1, le=120, description="Minimum green time before a switch.")
    max_green: int = Field(
        0,
        ge=0,
        le=600,
        description="After this many seconds of green the signal switches by itself, whatever "
        "the controller wants. 0 = no limit.",
    )
    yellow: int = Field(3, ge=1, le=10, description="Yellow (amber) duration in seconds.")
    all_red: int = Field(
        2,
        ge=0,
        le=10,
        description="Minimum all-red clearance. Extended until the box is empty.",
    )
    decision_interval: int = Field(
        5,
        ge=1,
        le=60,
        description="Once a switch is allowed, the controller is asked again every N seconds.",
    )

    # Road geometry ---------------------------------------------------------
    junction: str = Field(
        CROSSROADS.name, description="Lanes and light phases: a name in junction.JUNCTIONS."
    )
    approach_length: float = Field(
        100.0, ge=50.0, description="Entry point to stop line (m). Holds ~14 queued cars."
    )
    box_length: float = Field(20.0, gt=0.0, description="Width of the conflict area (m).")
    exit_length: float = Field(100.0, gt=0.0, description="Box exit to removal point (m).")

    # Vehicle dynamics (simple constant-time-gap car following) ---------
    vehicle_length: float = Field(5.0, gt=0.0)
    max_speed: float = Field(13.9, gt=0.0, description="13.9 m/s = 50 km/h.")
    acceleration: float = Field(2.5, gt=0.0, description="Maximum acceleration (m/s²).")
    comfortable_deceleration: float = Field(3.0, gt=0.0, description="Used to stop at red (m/s²).")
    max_deceleration: float = Field(
        4.5, gt=0.0, description="Used for the yellow dilemma-zone decision (m/s²)."
    )
    walking_speed: float = Field(1.2, gt=0.0, description="Pedestrians' speed (m/s).")
    min_gap: float = Field(2.0, ge=0.0, description="Bumper-to-bumper gap at standstill (m).")
    time_headway: float = Field(1.5, gt=0.0, description="Desired time gap to the leader (s).")
    entry_speed: float = Field(10.0, ge=0.0, description="Speed of newly spawned vehicles.")
    spawn_clearance: float = Field(
        10.0, ge=0.0, description="Free space needed at the lane entry to spawn a vehicle (m)."
    )
    halt_speed: float = Field(
        0.5, gt=0.0, description="Below this speed a vehicle counts as waiting/queued."
    )

    @field_validator("junction")
    @classmethod
    def _known_junction(cls, name: str) -> str:
        if name not in JUNCTIONS:
            raise ValueError(f"unknown junction {name!r}, choose from {sorted(JUNCTIONS)}")
        return name

    @model_validator(mode="after")
    def _green_limits(self) -> SimConfig:
        if 0 < self.max_green <= self.min_green:
            raise ValueError("max_green must be 0 (no limit) or longer than min_green")
        return self

    @property
    def layout(self) -> Junction:
        return JUNCTIONS[self.junction]

    @property
    def stop_line(self) -> float:
        return self.approach_length

    @property
    def box_end(self) -> float:
        return self.approach_length + self.box_length

    @property
    def lane_end(self) -> float:
        return self.approach_length + self.box_length + self.exit_length


# --------------------------------------------------------------------------- #
# Rewards
# --------------------------------------------------------------------------- #
class RewardKind(StrEnum):
    CONGESTION = "congestion"  # Reward A: penalise queued vehicles
    THROUGHPUT = "throughput"  # Reward B: reward vehicles entering the intersection
    BALANCED = "balanced"  # Reward C: throughput - queues - unfairness


class RewardConfig(_Frozen):
    kind: RewardKind = RewardKind.CONGESTION
    w_queue: float = Field(1.0, ge=0.0, description="Weight of the queue-length penalty.")
    w_throughput: float = Field(0.5, ge=0.0, description="Weight of the throughput bonus.")
    w_fairness: float = Field(
        0.5, ge=0.0, description="Weight of the longest-wait (fairness) penalty."
    )
    switch_penalty: float = Field(
        0.0, ge=0.0, description="Subtracted once each time the signal actually switches."
    )
    w_pedestrian: float = Field(
        1.0,
        ge=0.0,
        description="How much a waiting pedestrian counts in the queue term, compared with a car.",
    )
    queue_norm: float = Field(20.0, gt=0.0, description="Queue normaliser Q_N (vehicles).")
    wait_norm: float = Field(60.0, gt=0.0, description="Waiting-time normaliser W_N (seconds).")
    departure_norm: float = Field(
        1.0, gt=0.0, description="Throughput normaliser D_N (vehicles/second, ~2 lanes × 0.5)."
    )


# --------------------------------------------------------------------------- #
# Agent
# --------------------------------------------------------------------------- #
class EpsilonSchedule(StrEnum):
    LINEAR = "linear"  # linear from start to min over `epsilon_decay_fraction` of the episodes
    EXPONENTIAL = "exponential"  # epsilon *= epsilon_decay after every episode


class LearningRateSchedule(StrEnum):
    CONSTANT = "constant"  # the same α for every update
    VISITS = "visits"  # α shrinks with the number of updates of that state-action pair


class Sight(StrEnum):
    """Which cars a controller can count. Everything else is invisible to it."""

    HALTED = "halted"  # only cars standing before the stop line or waiting at the entry
    ALL_CARS = "all_cars"  # also the cars that are still driving towards the stop line


class AgentConfig(_Frozen):
    sees: Sight = Field(
        Sight.HALTED, description="Which cars are counted in the state (what the agent can see)."
    )
    # Defaults chosen by a sweep over α ∈ {0.1, 0.2, 0.3} × γ ∈ {0.95, 0.97, 0.98} on 4 seeds
    # (see docs/RESULTS.md): γ = 0.95 / α = 0.2 gave the most stable greedy policies.
    learning_rate: float = Field(
        0.2,
        gt=0.0,
        le=1.0,
        description="α in the Q-learning update (VISITS: the largest α, used at first).",
    )
    learning_rate_schedule: LearningRateSchedule = LearningRateSchedule.CONSTANT
    learning_rate_decay: float = Field(
        0.8,
        gt=0.0,
        le=1.0,
        description="VISITS: ω in α = 1 / n^ω for the n-th update of a state-action pair.",
    )
    learning_rate_min: float = Field(0.01, gt=0.0, le=1.0, description="VISITS: the smallest α.")
    discount_factor: float = Field(
        0.95,
        gt=0.0,
        le=1.0,
        description="γ per simulated second. A 5 s decision interval is discounted by "
        "γ⁵ ≈ 0.77 (effective horizon ≈ 20 s).",
    )
    epsilon_start: float = Field(1.0, ge=0.0, le=1.0)
    epsilon_min: float = Field(0.05, ge=0.0, le=1.0)
    epsilon_schedule: EpsilonSchedule = EpsilonSchedule.LINEAR
    epsilon_decay_fraction: float = Field(
        0.6, gt=0.0, le=1.0, description="LINEAR: fraction of episodes over which ε decays."
    )
    epsilon_decay: float = Field(
        0.99, gt=0.0, le=1.0, description="EXPONENTIAL: per-episode multiplicative decay."
    )
    q_init: float = Field(0.0, description="Initial Q-value for every state-action pair.")
    queue_bins: tuple[int, ...] = Field(
        (0, 1, 3, 6, 10, 15),
        description="Lower edges of the car-count bins (vehicles per phase). "
        "(0,1,3,6,10,15) -> bins 0 | 1-2 | 3-5 | 6-9 | 10-14 | 15+.",
    )
    green_age_bins: tuple[int, ...] = Field(
        (0, 10, 30),
        description="Lower edges of the 'time since a switch became allowed' bins, in seconds.",
    )

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.epsilon_min > self.epsilon_start:
            raise ValueError("epsilon_min must be <= epsilon_start")
        if (
            self.learning_rate_schedule is LearningRateSchedule.VISITS
            and self.learning_rate_min > self.learning_rate
        ):
            raise ValueError("learning_rate_min must be <= learning_rate")
        for name in ("queue_bins", "green_age_bins"):
            edges = getattr(self, name)
            if len(edges) < 1 or edges[0] != 0 or list(edges) != sorted(set(edges)):
                raise ValueError(f"{name} must start at 0 and be strictly increasing")
        return self


# --------------------------------------------------------------------------- #
# Training / evaluation
# --------------------------------------------------------------------------- #
class TrainConfig(_Frozen):
    num_episodes: int = Field(300, ge=1, le=100_000)
    seed: int = Field(42, ge=0, description="Master seed: traffic, exploration, evaluation.")
    eval_every: int = Field(
        25, ge=0, description="Greedy evaluation every N training episodes (0 disables)."
    )
    eval_episodes_during_training: int = Field(3, ge=1, le=100)
    eval_episodes: int = Field(
        20, ge=1, le=1000, description="Episodes for the final controller comparison."
    )


class ExperimentConfig(_Frozen):
    name: str = "experiment"
    traffic: TrafficConfig = TrafficConfig()
    sim: SimConfig = SimConfig()
    reward: RewardConfig = RewardConfig()
    agent: AgentConfig = AgentConfig()
    train: TrainConfig = TrainConfig()

    def with_updates(self, **sections: dict) -> ExperimentConfig:
        """Return a copy with some fields of some sections replaced.

        >>> cfg = ExperimentConfig().with_updates(agent={"learning_rate": 0.5})
        """
        data = self.model_dump()
        for section, values in sections.items():
            if isinstance(values, dict):
                data[section].update(values)
            else:
                data[section] = values
        return ExperimentConfig.model_validate(data)

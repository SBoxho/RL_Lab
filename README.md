# RL Traffic Lab

An interactive laboratory for **watching** a reinforcement-learning agent learn to run the
traffic lights of a four-way intersection.

A tabular Q-learning agent controls one intersection in a small, transparent traffic
simulator. The dashboard lets you:

* see every car;
* step through every decision;
* read the exact Q-learning update behind each one;
* watch the policy take shape;
* change the reward or the hyperparameters and compare against classic controllers on
  identical traffic.

The goal is not state-of-the-art traffic control. It is to make it easy to *see* what the
agent learns, why it acts as it does, and how training choices change its behaviour.

![Live Lab: the trained agent controlling the intersection, with its Q-values for the current decision](docs/images/live-lab.jpg)

## What you can do

| Tab | What it shows |
|---|---|
| **Live Lab** | Animated intersection with play, pause, single-second and single-decision steps, restart, and ½× to 64× speed. Choose the controller: *learn live* (the episode you watch **is** training), the greedy Q-agent, or one of five rule-based controllers. Side cards show the current state, both Q-values, explore vs. greedy, and the last TD update written out number by number. |
| **Training** | Fast training in a separate process, with pause, resume and stop. Live learning curve with moving average, greedy evaluations on held-out traffic, ε, explored decisions, TD error, policy changes and states visited. |
| **Policy & decisions** | Heat maps of the greedy action, Q(SWITCH) − Q(KEEP), each Q-value, and visit counts, for every queue combination, green axis and green age. A state inspector, and a decision inspector listing every decision with the arithmetic of its update. |
| **Experiment Lab** | Edit the hyperparameters, the reward function and its weights (its formula is displayed), the traffic scenario and the signal timing, or load a preset. Evaluate the agent against the baselines on matched seeds, and save the run. |
| **Compare runs** | Overlay the learning curves and the evaluation results of saved runs. |

![Training tab: learning curve with greedy evaluations](docs/images/training.jpg)

![Policy tab: greedy action per state, faded by visit count](docs/images/policy.jpg)

## Quick start

You need [uv](https://docs.astral.sh/uv/). It installs the right Python (3.13) and all
dependencies on first use.

```bash
git clone https://github.com/SBoxho/RL_Lab.git
cd RL_Lab
uv sync

uv run rl-traffic ui          # open the dashboard at http://localhost:8080
```

The dashboard only accepts connections from your own computer. `--host 0.0.0.0` opens it to
your network; there is no login, so only do that on a network you trust.

### Headless

```bash
uv run python train.py                       # edit the CONFIGURATION block at the top first
uv run rl-traffic train --scenario uneven --reward balanced --episodes 300
uv run rl-traffic list                       # saved runs in experiments/
uv run rl-traffic eval  experiments/<run>    # re-evaluate a saved agent vs. the baselines
uv run rl-traffic compare experiments/<run-a> experiments/<run-b>
```

Each run is saved to `experiments/<timestamp>_<name>_s<seed>/`. It contains:

* `config.json`, which reproduces the run;
* `meta.json`, with the git commit and package versions;
* `episodes.csv`, `evals.csv` and `comparison.csv`;
* `agent.npz`, the Q-table.

### Notebook and experiments

```bash
uv sync --extra notebook
uv run jupyter lab notebooks/walkthrough.ipynb
uv run python scripts/run_experiments.py       # reproduces docs/RESULTS.md (~2 min)
```

The notebook imports the same package as the dashboard. It walks through the simulator, the
state and reward, training, one update step by step, the learned policy, a baseline
comparison and a reward-design experiment.

## How it works

* **Simulator** (pure Python, about 40 000 simulated seconds per second):
  * four single-lane approaches with 1 s time steps;
  * constant-time-gap car following, which gives a saturation flow of about one car every 2 s;
  * a yellow dilemma zone;
  * an all-red phase that lasts until the box is clear;
  * reproducible Bernoulli arrivals for *balanced*, *uneven* and *rush-hour* scenarios.
* **Safety first:** the agent can only ask to **KEEP** or **SWITCH**. The signal controller
  enforces the minimum green, yellow and all-red times, and two conflicting greens are
  impossible by construction.
* **Agent:** NumPy tabular Q-learning with ε-greedy exploration (linear or exponential decay)
  and semi-MDP discounting, because one decision spans several seconds. The state is the
  North–South queue × East–West queue × green axis × green age, giving 216 states.
* **Rewards**, per simulated second (the dashboard shows the formula):

  | Reward | Formula |
  |---|---|
  | congestion | `−queued / 20` |
  | throughput | `0.5 · departed` |
  | balanced | `0.5 · departed − queued / 20 − 0.5 · min(longest_wait / 60, 2)` |

  An optional switch penalty can be added to any of them.
* **Fair evaluation:**
  * exploration off and no learning;
  * every controller runs on the same held-out traffic seeds;
  * results are reported over many episodes with 95 % confidence intervals.

The design, its trade-offs and the reasons behind the defaults are in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Results in one table

Mean wait in seconds, lower is better. Q-learning: 20 training seeds. Every controller: the
same 20 held-out 600 s episodes.

| Controller | Balanced | Uneven | Rush hour |
|---|---:|---:|---:|
| Q-learning | 5.4 ± 0.1 | 4.7 ± 0.1 | 9.7 ± 0.5 |
| Fixed-time, 30 s greens (untuned) | 8.6 ± 0.3 | 11.4 ± 1.4 | 17.4 ± 2.3 |
| Queue-based (counts halted cars) | 5.2 ± 0.3 | 6.6 ± 0.4 | 10.4 ± 1.0 |
| Fixed-time, Webster's formula (knows the average demand) | 5.5 ± 0.2 | 4.8 ± 0.3 | 8.5 ± 0.9 |
| Max-pressure (also counts moving cars) | **4.5 ± 0.2** | **4.1 ± 0.2** | **7.6 ± 0.9** |

**What this shows:**

* From delayed rewards alone, the agent learns a policy about as good as sensible simple
  rules. It does not beat the best of them.
* Its waits are 37 % lower than with the 30 s plan on balanced traffic, but that plan is a
  weak opponent: a textbook formula closes the gap without any learning.
* Max-pressure wins on mean wait because it also sees moving cars, which are missing from the
  agent's state. What an agent can see limits what it can learn. The price is fairness: the
  longest waits are 32–54 s.

[docs/RESULTS.md](docs/RESULTS.md) has the full study:

* uneven and rush-hour traffic;
* how the reward choice changes worst-case waits (reward hacking);
* what happens without exploration.

## Project layout

```
src/rl_traffic_lab/
  config.py        every tunable value (validated with pydantic)
  sim/             signal state machine, arrivals, intersection, metrics, decision-level env
  rewards.py       the three reward functions
  agents/          Q-learning, state encoder, rule-based baselines
  training.py      one training generator shared by the CLI, notebook and dashboard
  evaluation.py    matched-seed greedy evaluation and statistics
  experiments.py   saving and loading runs (JSON / CSV / NPZ)
  cli.py           `rl-traffic` command
  ui/              NiceGUI dashboard; nothing outside ui/ depends on it
train.py           headless training with a visible configuration block
scripts/           reproducible experiments for docs/RESULTS.md
notebooks/         walkthrough notebook (executed, with outputs)
tests/             simulator, RL, evaluation, persistence and UI tests
```

## Development

```bash
uv run pytest            # about 10 s; add -m slow to also execute the notebook
uv run ruff check .
uv run ruff format --check .
```

The UI tests drive the real page in-process with NiceGUI's simulated user, so no browser
is needed. The simulator and agent depend only on NumPy and pydantic.

### Extending

* **New agents.** SARSA, DQN or PPO only need to implement the `Controller` protocol
  (`act`, and `learn` for learners). `Observation.to_array()` provides raw features for
  function approximators.
* **Gymnasium.** `uv sync --extra gym` adds `rl_traffic_lab.gym_env.TrafficGymEnv`, a
  standard `gymnasium.Env` around the same simulator, for use with external RL libraries.
* **Multiple intersections.** These would wrap several `Intersection` objects behind a
  multi-agent environment.

Neither is implemented here, by design.

## Limitations

* **Toy simulator.** One lane per approach, no turns or pedestrians, and an uncalibrated car
  model. The numbers illustrate the method and do not predict any real junction.
* **Coarse state.** The tabular state is binned and partially observable, so rarely visited
  states can hold odd actions. The policy view fades cells by visit count for that reason.
* **Halted cars only.** The agent does not see cars that are still moving, which costs it
  about a second of mean wait compared with max-pressure.

See [docs/RESULTS.md](docs/RESULTS.md#limitations) for details.

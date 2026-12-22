# Architecture

This document records the design of RL Traffic Lab and the reasoning behind it. It was
written after four parallel research passes: reinforcement learning, simulation, UI and
architecture/testing. Their conclusions are summarised here.

## Guiding principle

The question is not only *"can the agent improve traffic flow?"* but *"can a user see what
the agent is learning, why it chooses its actions, and how training conditions change its
behaviour?"* Every design choice below favours transparency over sophistication.

## Package layout

```
src/rl_traffic_lab/
  config.py          every tunable number (pydantic, frozen, JSON round-trip)
  junction.py        what a junction looks like: its lanes, crossings and green phases, as data
  sim/
    signal.py        phase state machine: green → yellow → all-red → green (safety rules)
    arrivals.py      reproducible arrival schedules for the traffic scenarios
    intersection.py  vehicles, car-following, queues, per-second tick
    metrics.py       per-vehicle and per-episode traffic metrics
    env.py           decision-level environment: reset(seed) / step(action)
  rewards.py         reward functions A (congestion), B (throughput), C (balanced)
  agents/
    base.py          Controller protocol, Decision, Transition, DecisionRecord
    encoders.py      Observation → discrete state index for tabular learning
    q_learning.py    NumPy tabular Q-learning agent
    baselines.py     fixed-time, queue-based, Webster and max-pressure controllers
  training.py        iter_training(): one generator shared by the CLI, notebook and UI
  paired.py          two controllers on identical traffic, second by second
  evaluation.py      matched-seed, greedy evaluation of any controller
  experiments.py     saving and loading runs (JSON / CSV / NPZ in experiments/)
  cli.py             headless `rl-traffic train | eval | compare | ui`
  ui/                NiceGUI dashboard; nothing outside ui/ imports it
```

The simulator and agent depend only on NumPy and pydantic. Both can be used
without the UI, from the notebook, the CLI or tests.

## Junction description

`junction.py` is the only place that knows how many lanes and light phases there are.

* A **lane** has a name, the arm its cars come from, the arm they leave by, its share of that
  arm's traffic, and whether it belongs to the main road (the busy one in uneven and rush-hour
  traffic).
* A **crossing** is a zebra where pedestrians cross one or more arms. It has its own light.
* A **green phase** has a name and the lanes and crossings that get green together. The signal
  serves the phases in order, and SWITCH means "go to the next phase".

Everything else follows from these lists: the lights, the traffic columns, one car-count
bin per phase in the agent's state, the Webster plan, the queue and pressure rules, the queue
metrics and the labels on screen. A phase whose lanes would cross or merge is refused when the
junction is built, and so is a phase that gives green to pedestrians and to any car that starts
or ends at an arm they cross. A conflicting green cannot be described, let alone shown.

`SimConfig.junction` selects a junction by name:

| Name | Lanes | Phases | States |
|---|---|---|---:|
| `crossroads` (default) | N, S, E, W, all straight on | North–South · East–West | 216 |
| `left_turns` | the same, plus a left-turn lane from N and from S | North–South · North–South left turn · East–West | 1,944 |
| `t_junction` | N and S straight on, N left, S right, E left, E right | North–South (with S right) · North left turn · East | 1,944 |
| `pedestrian_crossing` | N and S straight on, and a zebra across them | North–South · Pedestrians | 216 |

With `left_turns`, as many cars arrive as at the crossroads, and one in four of those on the
North–South road turns left. A left turn crosses the oncoming lane, so it has its own green
arrow (a *protected* left turn).

With `t_junction`, a side road from the East ends at the main road, and there is no arm in the
West. Every arm has two lanes, one for each direction its cars can take. One in four cars on the
main road turns into the side road, and half of the cars from the side road turn each way. Each
arm is as busy as at the crossroads, so a quarter fewer cars arrive in total.

With `pedestrian_crossing`, a straight road has a zebra crossing with its own light. Cars and
pedestrians take turns. Pedestrians arrive at `TrafficConfig.pedestrian_rate` per second
(Bernoulli, like the cars; 0.05 by default), whatever the car scenario. There is no side road,
so *uneven* traffic is the same as *balanced* here. The second count in the agent's state is the
number of pedestrians waiting.

The policy map can only show two counts at a time. Its rows are the first phase and its columns
the last one. Buttons choose the count of any phase in between, and they follow the live state.

**Simplifications:**

* The phases have a fixed order and none can be skipped, so the arrow also comes when nobody
  wants to turn left. Each phase costs at least 15 s (10 s green, 3 s yellow, 2 s all red).
* Turning cars drive as fast as the others, and every path through the junction is 20 m long.
* At `left_turns`, only cars from the main road turn, and only to the left.
* Every lane has green in exactly one phase. A real signal would often let cars turn right in a
  second phase too, for example E right together with N left.
* A right turn is drawn shorter than the other paths, so the cars seem to slow down in it. In
  the simulator they keep their speed.

## Simulation model (custom, pure Python)

SUMO/TraCI was rejected: there is a socket round-trip per call, the car model is a black box, and the install is heavy. CityFlow was rejected because it has no Windows wheels.
A purpose-built simulator is small, fully testable, and renders exactly what it computes.

* **Time.** Discrete steps of 1 s.
* **Geometry.** By default four single lanes (N, S, E, W), straight-through only. Each lane has a
  1-D coordinate `s`:
  * entry at 0
  * stop line at 100 m (room for about 14 queued cars)
  * conflict box 100–120 m
  * vehicle removed at 220 m
* **Car following.** A constant-time-gap model, collision-free by construction. Each lane is updated
  front to back, and each car's speed is bounded by:
  * its maximum speed
  * its acceleration limit
  * the gap to its leader
  * the stop line, when the light is red or yellow and the car is not committed

  Saturation flow (≈ 1 vehicle per 2 s) and start-up delay emerge from this.
* **Yellow dilemma zone.** At yellow onset, vehicles that cannot stop at `max_deceleration`
  are marked *committed* and proceed. All others stop.
* **All-red clearance.** All-red lasts at least `all_red` seconds and continues until the
  conflict box is empty. A conflicting green can never start with a vehicle in the box.
* **Arrivals.** Bernoulli per second and per lane, drawn from a per-episode
  `numpy.random.Generator`. They are pre-generated for the whole episode, so traffic is identical
  regardless of the controller. When the lane entry is occupied, vehicles wait in an entry
  backlog: demand is conserved and their waiting time counts.
* **Queue.** Halted vehicles (speed < 0.5 m/s) before the stop line, plus the entry backlog.
* **Pedestrians.** They wait at the kerb until their light is green, then everyone waiting
  steps onto the crossing at once and walks across at `walking_speed` (1.2 m/s: 6 s for 7 m).
  Their light shows yellow (a blinking red on screen) while the phase ends, and nobody starts
  then. The all-red that follows lasts until the last of them has reached the other side. A
  pedestrian's wait runs from arriving at the kerb to stepping onto the crossing.

## Decision process (semi-MDP)

The controller never switches lights directly. It answers **KEEP** or **SWITCH** at
*decision points*:

* the current phase is green, and
* at least `min_green` seconds have elapsed, then
* every `decision_interval` (5 s) after that.

If `max_green` is set (it is off by default), the signal also switches by itself once a green
has lasted that long, whichever controller is running. A KEEP that runs into the limit simply
takes longer: its step covers the forced switch and ends at the first decision of the next
green. The agent therefore learns what the limit does without being told about it, and it pays
no switch penalty for a switch it did not choose.

Yellow, all-red and min-green seconds run automatically. This removes meaningless decisions
(a switch that would be refused) and keeps every decision visible in the UI.

`env.step(action)` advances the simulator to the next decision point (τ seconds) and returns
the per-second rewards. The Q-learning target uses proper semi-MDP discounting:

```
G      = Σ_{k<τ} γ^k r_{t+k}
target = G + γ^τ max_a' Q(s', a')       (no bootstrap only if terminated)
```

Here γ is per simulated second, default 0.95 (see *Default hyperparameters* below). Episodes end
by **time-limit truncation**, which is not a true terminal state, so the last update still
bootstraps.

## State representation (216 states at the crossroads)

| Component | Values |
|---|---|
| North–South queue (N+S halted + backlog), binned | 0 · 1–2 · 3–5 · 6–9 · 10–14 · 15+ |
| East–West queue, binned | same 6 bins |
| Current green axis | NS / EW |
| Green age beyond `min_green` | 0–9 s · 10–29 s · 30 s+ |

At the crossroads this gives 6 × 6 × 2 × 3 = 216 states × 2 actions = 432 Q-values, few enough that the user can
watch every one of them.

**What the agent can see** is a setting (`AgentConfig.sees`). `halted`, the default, counts the
cars in the table above. `all_cars` also counts the cars still driving towards the stop line,
with the same bins and the same number of states. `docs/RESULTS.md` compares them. Every
controller declares its `sees`, and the Live Lab uses that to fade the cars it cannot count.

**Limitations:**

* Bins hide exact counts.
* Aggregating N+S hides imbalance within an axis.
* Approaching vehicles are invisible by default, and arrival rates always are.
* Under rush hour the demand changes over time without appearing in the state.

The problem is therefore a POMDP, and tabular Q-learning offers no guarantees here. Those
failure modes are part of what the lab demonstrates.

## Rewards (per simulated second, summed over a decision)

| Kind | r_t |
|---|---|
| A — congestion | −w_q · q_total / Q_N |
| B — throughput | w_d · departures / D_N |
| C — balanced | w_d · departures / D_N − w_q · q_total / Q_N − w_f · min(max_wait / W_N, 2) |

An optional `switch_penalty` is subtracted on every actual switch. At a pedestrian crossing,
q_total also counts the pedestrians waiting, each with weight `w_pedestrian` (w_p, 1 = a car).
The throughput reward only counts cars, so it gives the agent no reason to let anyone cross.

Expected reward hacking:

* **B** can hold the busy road green and starve the minor road. A saturated queue discharges
  steadily, and every switch costs yellow + all-red seconds with zero departures.
* A large switch penalty produces "never switch".

## Tie-breaking and evaluation

With `q_init = 0`, every unvisited state has tied Q-values. A deterministic `argmax` would
always pick KEEP in such states, so an untrained greedy agent would never switch and would
starve one road for the whole episode. Ties are therefore broken at random:

* while training, with the agent's exploration generator;
* during greedy evaluation, with a generator re-seeded for each evaluation episode, so
  evaluations stay reproducible and an untrained agent behaves like a random controller
  rather than a degenerate one.

Note that with mostly negative rewards (congestion, balanced), `q_init = 0` is *optimistic*.
Untried actions look better than tried ones, which drives some exploration even with ε = 0.
`docs/RESULTS.md` shows the effect.

## Default hyperparameters

| Parameter | Default | Why |
|---|---|---|
| Learning rate α | 0.2 | A small sweep over α and γ (4 training seeds, balanced traffic) found α = 0.2 with γ = 0.95 the most stable: none of its greedy evaluations collapsed. |
| Learning-rate schedule | constant | The alternative, `visits`, shrinks α as 1 / n^ω per state-action pair (ω = 0.8, floor 0.01). It gives steadier results, best with α = 0.5 at the start. |
| Discount γ (per second) | 0.95 | With 0.98, rarely visited "keep green" self-loop states stayed under-estimated for longer, and greedy evaluations occasionally collapsed into never switching. |
| ε schedule | linear 1.0 → 0.05 over 60 % of training | Exploration early, then mostly greedy behaviour so the learning curve reflects the policy. |
| Episodes | 300 × 600 s | About 6 s of CPU time. On balanced traffic, the greedy evaluation typically plateaus within about 100 episodes (see the notebook). |
| Decision interval | 5 s after a 10 s minimum green | Short enough to react, long enough for each decision to matter. |

## Training vs. visualisation

| Mode | Where it runs | What you see |
|---|---|---|
| **Learn live** | UI process, one simulated second per animation frame | The visible episode *is* training. Every decision updates the Q-table, and the inspector shows the real TD update. |
| **Fast train** | Separate worker process (`multiprocessing`, spawn) | Training at full speed. Snapshots (episode metrics, Q-table copies) stream back through a queue. The live view meanwhile plays the latest policy. |

Pure-Python training holds the GIL, so a thread would make the animation stutter. A process
keeps the UI responsive. The worker exits by itself when the app is gone.

All mutable state lives in one `LabSession` per browser tab, and sessions never share
experiment state. A session belongs to the tab rather than the page (`ui/store.py`), so a page
reload or a dropped connection does not lose the agent. It is dropped 10 minutes after the
tab is closed.

**Whole episodes only.** A visible training episode that is abandoned (restart, controller
change, fast training) is rolled back. Evaluations and saved runs use the agent as it was after
its last complete episode. Learning live and fast training therefore always give the same
Q-table for the same configuration.

**Side by side** (`paired.py`) runs two simulators on one array of arrivals, without learning or
exploring. Each side gets its own copy of its controller, so it cannot affect training. The
traffic is an evaluation episode, so each side ends with exactly the metrics that `evaluate()`
reports for it. Its waiting-time curve adds up the cars waiting in each second, which equals the
sum of all individual waiting times.

## UI

NiceGUI 4.2 (Quasar + Vue + ECharts) was chosen over Streamlit, Dash, Panel and Gradio.
Streamlit's rerun model is the wrong fit for continuous animation and a background training process.

* **Intersection.** A custom canvas component. Python sends a compact frame (`t`, lights,
  cars as `[id, lane, s, v, halted, wait]`), and the browser tweens car positions between
  1-second frames with `requestAnimationFrame`. The simulator stays authoritative: the browser
  only interpolates.
* **Charts.** `ui.echart` with the canvas renderer. Charts are updated in batches at ≤ 2 Hz.

## Reproducibility

* One master seed.
* Training episode *i* uses `SeedSequence([seed, 0, i])`.
* Evaluation episode *j* uses `SeedSequence([seed, 1, j])`, a separate stream, so evaluation
  never reuses training traffic.
* Exploration uses its own stream, `SeedSequence([seed, 2])`.

Controllers are compared on identical evaluation seeds. Each saved run stores its config,
the package versions and the git commit. Confidence intervals are 95 % Student-t intervals
of the mean, because the number of episodes or seeds is small.

## Extensibility

* **Environment.** It follows the Gymnasium `reset`/`step` 5-tuple shape.
* **Observation.** It carries raw features, with `to_array()` for function approximators.
* **Controller protocol.** Agents implement `act(obs, explore)`, and learning agents add
  `learn(obs, decision, result)`, which returns a `DecisionRecord`. SARSA, DQN and PPO become new classes behind the same training loop.
* **Other junctions.** Add a `Junction` to `junction.JUNCTIONS` (see *Junction description*). It
  then appears in the Experiment Lab and in `rl-traffic train --junction`.
* **Multiple intersections.** These would wrap several `Intersection` objects behind a
  multi-agent env.

## Testing

* **Simulator** (`tests/test_signal.py`, `test_intersection.py`, `test_env.py`):
  * the phase sequence and the safety rules, with no conflicting greens ever;
  * minimum green and all-red clearance;
  * car following never produces overlaps;
  * saturation headway is about 2 s;
  * demand is conserved and runs are reproducible from seeds.
* **Junction description** (`test_junction.py`): unsafe junctions are refused, the left-turn
  junction works end to end, and files saved before the setting existed still load.
* **Pedestrians** (`test_pedestrians.py`): a crossing never shares a green with the cars that
  cross it, nobody starts on yellow, the all-red waits for the last pedestrian, and the reward,
  state, rules, metrics, tables and Gymnasium adapter all count the pedestrians.
* **RL** (`test_agents.py`, `test_training.py`): the Q-update arithmetic, semi-MDP
  discounting, truncation vs. termination, ε schedules, save/load, and a learning test
  (a trained agent beats an untrained one and the fixed-time plan).
* **Evaluation and persistence** (`test_training.py`, `test_experiments.py`, `test_paired.py`):
  matched seeds, statistics, identical traffic side by side, and the save → load round trip.
* **UI** (`test_session.py`, `test_store.py`, `test_worker.py`, `test_charts.py`, `test_ui.py`):
  * session logic without a browser, including a check that learning live produces exactly
    the same Q-table as headless training;
  * the training process: stopping, crashes, and no orphans when the app is killed;
  * chart builders;
  * the page driven by NiceGUI's simulated user.

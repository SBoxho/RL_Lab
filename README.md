# RL Traffic Lab

An interactive laboratory for **watching** a reinforcement-learning agent learn to run the
traffic lights of a road junction.

A tabular Q-learning agent controls one intersection in a small, transparent traffic
simulator. The dashboard lets you:

* see every car;
* step through every decision;
* read the exact Q-learning update behind each one;
* watch the policy take shape, and replay any stage of the training;
* change the reward or the hyperparameters and compare against classic controllers on
  identical traffic.

The goal is not state-of-the-art traffic control. It is to make it easy to *see* what the
agent learns, why it acts as it does, and how training choices change its behaviour.

![Live Lab: the trained agent controlling the intersection, with its Q-values for the current decision](docs/images/live-lab.jpg)

## What you can do

| Tab | What it shows |
|---|---|
| **Live Lab** | Animated intersection with play, pause, single-second and single-decision steps, restart, and ½× to 64× speed. Choose the controller: *learn live* (the episode you watch **is** training), the greedy Q-agent, or a rule-based controller. *Show what the controller sees* fades the cars it cannot count. Side cards show the current state, both Q-values, explore vs. greedy, and the last TD update written out number by number. |
| **Side by side** | Two junctions with exactly the same cars arriving, each run by a controller of your choice: an untrained agent, your agent, a rule, or any saved run. Queues, waiting times and a running verdict show who copes better. |
| **Tournament** | Two to eight controllers race on exactly the same cars, each at its own small junction, with live standings and a race chart. Let your saved agents compete with each other and with the rules. A championship then repeats this over many rounds and ranks everybody by average wait. It says so when the result is too close to tell. |
| **You vs. agent** | Run the lights yourself, with the keyboard or a big button, on exactly the same cars as your agent and by the same rules. The score compares the waiting times, and at the end you learn how often the agent would have decided like you. |
| **Training** | Fast training in a separate process, with pause, resume and stop. Live learning curve with moving average, greedy evaluations on held-out traffic, ε, explored decisions, TD error, policy changes and states visited. |
| **Learning race** | Two to four agents learn at the same time, on the same cars, each with its own settings. Pick a question, such as *How much should an agent explore?* or *How much is luck?*, or set up the agents yourself. Regular test drives without exploring show who is in front, and a final over 20 rounds compares them with a simple rule. You can keep any of them as your agent or save it. |
| **Learning replay** | Go back through the training with a slider, from the untrained agent to the newest one, or play it like a film. The junction shows the same second with the same cars at every stage, next to the policy map of that time. |
| **Policy & decisions** | Heat maps of the greedy action, Q(SWITCH) − Q(KEEP), each Q-value, and visit counts, for every queue combination, green phase and green age. A state inspector, and a decision inspector listing every decision with the arithmetic of its update. |
| **Experiment Lab** | Starts with the few settings a newcomer needs. *Show advanced settings* reveals the rest, and hidden settings that differ from their default are always named. Choose the junction (plain crossroads, left-turn lanes with a green arrow, a T-junction, a pedestrian crossing, or two linked crossroads) and which cars the agent can see. Edit the hyperparameters, the reward function and its weights (its formula is displayed), the traffic scenario and the signal timing, or load a preset. Draw your own rush hour with the mouse, one curve per road. Evaluate the agent against the baselines on matched seeds, and save the run. |
| **Compare runs** | Overlay the learning curves and the evaluation results of saved runs. |

**New here?** On your first visit, the page offers a short tour of the main tabs. The help button in
the header starts it again at any time.

**Make it yours:** give your agent a name and a colour, which it keeps in every race and chart and
in its saved runs. Switch between a dark and a light theme, where the junctions turn from night to
day. Your choices, the experiment settings, your traffic drawing and your games are still there on
your next visit. They are stored in your browser only, and one button forgets them all.

![Side by side: after 10 minutes of the same uneven traffic, 34 cars wait at the untrained agent's junction and 1 at the trained agent's](docs/images/side-by-side.jpg)

*The same traffic with an untrained agent (left) and a trained one (right). This is a hard
day for the untrained agent: on average it makes cars wait 13.7 s instead of 33.5 s.*

![Tournament: six controllers in a race on the same cars, with live standings and each controller's junction](docs/images/tournament.jpg)

![Championship: the ranking after 20 rounds, and how the averages settled](docs/images/championship.jpg)

![You vs. agent: the same cars at your junction (left) and at the agent's, with the score so far](docs/images/you-vs-agent.jpg)

![Light theme: a game against an agent called Speedy, with its own colour](docs/images/light-theme.jpg)

![Draw your own rush hour: one curve per road, in cars per minute](docs/images/draw-traffic.jpg)

![Training tab: learning curve with greedy evaluations](docs/images/training.jpg)

![Learning race: three agents that explore differently, after 180 of 300 training episodes](docs/images/learning-race.jpg)

![Learning replay: the agent after 75 of 300 training episodes, the junction it controls and its policy map at that stage](docs/images/learning-replay.jpg)

![Policy tab: greedy action per state, faded by visit count](docs/images/policy.jpg)

![The second junction: left-turn lanes with their own green arrow](docs/images/left-turns.jpg)

![The third junction: a T-junction where cars turn left and right](docs/images/t-junction.jpg)

![The fourth junction: a pedestrian crossing, where cars and pedestrians take turns](docs/images/pedestrian-crossing.jpg)

![The fifth layout: two linked crossroads, where cars released by one light drive on to the next](docs/images/linked-crossroads.jpg)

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
uv run rl-traffic train --sees all_cars --lr 0.5 --lr-schedule visits   # the strongest agent
uv run rl-traffic train --junction left_turns --sees all_cars --lr 0.5 --lr-schedule visits --episodes 1000
uv run rl-traffic train --junction t_junction --max-green 45 --sees all_cars --lr 0.5 --lr-schedule visits --episodes 1000
uv run rl-traffic train --junction linked_crossroads --max-green 45 --sees all_cars --lr 0.5 --lr-schedule visits
uv run rl-traffic list                       # saved runs in experiments/
uv run rl-traffic eval  experiments/<run>    # re-evaluate a saved agent vs. the baselines
uv run rl-traffic compare experiments/<run-a> experiments/<run-b>
```

Each run is saved to `experiments/<timestamp>_<name>_s<seed>/`. It contains:

* `config.json`, which reproduces the run;
* `meta.json`, with the git commit and package versions;
* `episodes.csv`, `evals.csv` and `comparison.csv`;
* `agent.npz`, the Q-table;
* `checkpoints.npz`, the Q-table at earlier stages, for the learning replay.

### Notebook and experiments

```bash
uv sync --extra notebook
uv run jupyter lab notebooks/walkthrough.ipynb
uv run python scripts/run_experiments.py       # reproduces docs/RESULTS.md (about 35 min)
```

The notebook imports the same package as the dashboard. It walks through the simulator, the
state and reward, training, one update step by step, the learned policy, a baseline
comparison and a reward-design experiment.

## How it works

* **Simulator** (pure Python, about 40 000 simulated seconds per second):
  * a choice of five layouts, with 1 s time steps: a crossroads with four straight lanes,
    one with protected left turns, a T-junction where a side road ends at the main road, a
    straight road with a pedestrian crossing, or two crossroads linked by a main road;
  * constant-time-gap car following, which gives a saturation flow of about one car every 2 s;
  * a yellow dilemma zone;
  * an all-red phase that lasts until the box (and the zebra crossing) is clear;
  * reproducible Bernoulli arrivals for *balanced*, *uneven* and *rush-hour* scenarios, and for
    traffic that you draw.
* **Safety first:** the agent can only ask to **KEEP** or **SWITCH**. The signal controller
  enforces the minimum green, yellow and all-red times, and two conflicting greens are
  impossible by construction. An optional maximum green time ends a green that lasts too long.
* **Agent:** NumPy tabular Q-learning with ε-greedy exploration (linear or exponential decay)
  and semi-MDP discounting, because one decision spans several seconds. The state is the
  North–South queue × East–West queue × green phase × green age, giving 216 states (1,944 at
  the two larger junctions). At two linked crossroads, one table runs both lights. A setting lets the agent count moving cars as well as halted ones.
* **Rewards**, per simulated second (the dashboard shows the formula):

  | Reward | Formula |
  |---|---|
  | congestion | `−queued / 20` |
  | throughput | `0.5 · departed` |
  | balanced | `0.5 · departed − queued / 20 − 0.5 · min(longest_wait / 60, 2)` |

  An optional switch penalty can be added to any of them. At the pedestrian crossing,
  `queued` also counts the pedestrians waiting, each weighted by `w_p`.
* **Fair evaluation:**
  * exploration off and no learning;
  * every controller runs on the same held-out traffic seeds;
  * results are reported over many episodes with 95 % confidence intervals.

The design, its trade-offs and the reasons behind the defaults are in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Results in one table

Plain crossroads. Mean wait in seconds, lower is better. Q-learning: 20 training seeds. Every controller: the
same 20 held-out 600 s episodes.

| Controller | Balanced | Uneven | Rush hour |
|---|---:|---:|---:|
| Q-learning, sees halted cars (default) | 5.4 ± 0.1 | 4.7 ± 0.1 | 9.7 ± 0.5 |
| Q-learning, sees all cars, shrinking learning rate | **4.4 ± 0.0** | **4.1 ± 0.0** | **7.5 ± 0.3** |
| Fixed-time, 30 s greens (untuned) | 8.6 ± 0.3 | 11.4 ± 1.4 | 17.4 ± 2.3 |
| Queue-based (counts halted cars) | 5.2 ± 0.3 | 6.6 ± 0.4 | 10.4 ± 1.0 |
| Fixed-time, Webster's formula (knows the average demand) | 5.5 ± 0.2 | 4.8 ± 0.3 | 8.5 ± 0.9 |
| Max-pressure (a simple rule that sees all cars) | **4.5 ± 0.2** | **4.1 ± 0.2** | **7.6 ± 0.9** |

**What this shows:**

* **What an agent can see limits what it can learn.** The default agent only counts halted
  cars. Counting the moving ones too cuts its mean wait by 11–16 %, with the same algorithm
  and the same 216 states. Adding a learning rate that shrinks with experience makes it
  14–22 %.
* From delayed rewards alone, the better-sighted agent draws level with the best simple rule.
  It does not clearly beat it on mean wait, but on uneven traffic its longest waits are much
  shorter (34 s against 53 s).
* **How much training helps depends on the traffic.** It cuts the mean wait of an untrained
  agent, which switches at random, by 66 % on uneven traffic and 56 % at rush hour. On
  balanced traffic it is only 22 %, because switching often at random already works fairly
  well there.
* **A harder junction shows the limits of a table.** With left-turn lanes and a third phase,
  the agent has nine times as many states. After 1,000 episodes the better-sighted agent is
  close to the best rules, but 4 of its 60 training runs get stuck in a traffic jam they rarely
  saw in training.
* **A simple safety rule fixes that.** With a maximum green time of 45 s, no run gets stuck. The
  agent then beats Webster's plan on balanced and uneven traffic and is level with it at rush
  hour.
* **At a T-junction, a rule wins.** Max-pressure has the lowest waits in all three traffic
  patterns, and none of 240 trained agents beats it. The strongest agent does beat Webster's
  plan.
* **What the reward ignores, the agent neglects.** At a pedestrian crossing, an agent trained
  to move cars makes pedestrians wait about a minute. Counting waiting pedestrians in the
  reward brings that down to 6–11 s, and a weight sets the trade-off between cars and
  pedestrians. Max-pressure also makes them wait (13–31 s), because a few pedestrians rarely
  outnumber the cars.
* **Two lights in a row: seeing what comes beats a fixed rhythm.** One agent runs both lights
  of a main road, and each light sees only its own roads. With a maximum green of 45 s, it beats
  a green wave (a fixed plan timed so that cars reach the second light on green) in all 60
  training runs. With max-pressure, cars still wait slightly less than with the average agent.
* The default agent's waits are 37 % lower than with the 30 s plan on balanced traffic, but
  that plan is a weak opponent: a textbook formula closes the gap without any learning.

[docs/RESULTS.md](docs/RESULTS.md) has the full study:

* uneven and rush-hour traffic;
* how the reward choice changes worst-case waits (reward hacking);
* what happens without exploration;
* what changes when the agent can also see moving cars;
* left-turn lanes: a third phase, nine times as many states and a rare, severe failure;
* a maximum green time that prevents this failure;
* a T-junction, where max-pressure beats every trained agent;
* a pedestrian crossing, where the reward decides who waits;
* two linked crossroads, against a green wave.

## Project layout

```
src/rl_traffic_lab/
  config.py        every tunable value (validated with pydantic)
  junction.py      the lanes and green phases, as data that every other part reads
  sim/             signal state machine, arrivals, intersection, metrics, decision-level env,
                   and the network that joins several junctions
  rewards.py       the three reward functions
  agents/          Q-learning, state encoder, rule-based baselines
  training.py      one training generator shared by the CLI, notebook and dashboard
  paired.py        two or more controllers on identical traffic, second by second
  game.py          a person against a controller, with a score
  tournament.py    many rounds with several controllers, and their ranking
  replay.py        copies of the agent at several stages of its training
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
uv run pytest            # about a minute; add -m slow to also execute the notebook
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
* **Other junctions.** Lanes and green phases are data in `junction.py`. Add a junction there
  and the simulator, agent, rules, metrics and dashboard can use it. The drawing supports
  two, three or four roads, and one zebra crossing across a straight road.
* **More linked junctions.** A layout can repeat a junction at several sites and join their
  lanes with links. Two linked crossroads are included. The drawing places the sites in one
  row, from West to East.

## Limitations

* **Toy simulator.** At most one lane per direction, pedestrians only at a mid-block crossing,
  and an uncalibrated car model. The numbers illustrate the method and do not predict any real junction.
* **Coarse state.** The tabular state is binned and partially observable, so rarely visited
  states can hold odd actions. The policy view fades cells by visit count for that reason.

See [docs/RESULTS.md](docs/RESULTS.md#limitations) for details.

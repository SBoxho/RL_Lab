# Results

Every number on this page was produced by

```
uv run python scripts/run_experiments.py
```

The script runs in about 40 s on a laptop with all cores. Raw per-episode results are in
[`docs/results/*.csv`](results/), and the generated tables are in
[`docs/results/summary.md`](results/summary.md). Nothing here is estimated or hand-edited.

## Setup

* **Training.** 5 training seeds (0–4) × 300 episodes × 600 simulated seconds per variant,
  using the default hyperparameters (α = 0.2, γ = 0.95 per second, ε linear 1.0 → 0.05 over
  60 % of training) unless stated otherwise.
* **Evaluation.**
  * Every trained agent is evaluated **greedily** (ε = 0, no learning) on **20 held-out
    traffic episodes**.
  * The traffic comes from evaluation seed 2026, a different random stream from any
    training traffic.
  * The fixed-time (30 s greens) and queue-based controllers are evaluated on exactly the
    same 20 episodes.
* **Statistics.**
  * Q-learning rows show the mean over the 5 training seeds ± a 95 % Student-t CI across
    those seeds, where each seed's value is averaged over its 20 evaluation episodes.
  * The baselines are deterministic, so their rows show the mean ± 95 % CI across the 20
    evaluation episodes.
  * The two kinds of interval measure different things: variation between training runs vs.
    variation between traffic days. Compare means, and read the CIs as "how much this number
    moves".

| Metric | Meaning |
|---|---|
| `mean_wait` | Mean time a vehicle spends halted or held at the entry, over all vehicles, including those still waiting when the episode ends (s). |
| `p95_wait`, `max_wait` | 95th percentile and maximum of the same per-vehicle waits (s). |
| `starvation` | Longest time any approach stayed red while it had a queue (s). |
| `throughput` | Vehicles that crossed the stop line in the 600 s episode. |
| `mean_queue_ns`, `mean_queue_ew` | Mean number of halted vehicles on each axis. |
| `switches_per_hour` | Phase changes per simulated hour. |

## 1. Balanced traffic (congestion reward)

| Controller | mean wait | p95 wait | max wait | starvation | throughput | switches / h |
|---|---:|---:|---:|---:|---:|---:|
| Q-learning | 5.6 ± 0.7 | 18.4 ± 3.3 | 26.7 ± 4.9 | 23.2 ± 5.2 | 275.7 ± 0.6 | 215.8 ± 23.9 |
| Fixed-time (30 s) | 8.6 ± 0.3 | 31.9 ± 0.6 | 37.5 ± 1.0 | 37.0 ± 0.5 | 274.8 ± 7.0 | 102.0 ± 0.0 |
| Queue-based | 5.2 ± 0.3 | 16.7 ± 0.4 | 23.6 ± 1.5 | 19.5 ± 1.0 | 275.9 ± 7.0 | 229.2 ± 2.0 |

* Q-learning cuts the mean wait by about **35 %** compared with the fixed-time plan, and the
  95th-percentile wait by about 40 %.
* It does **not** beat the simple queue-actuated controller. On every waiting metric it is
  close to, and slightly worse than, that rule. This is an expected and honest result for a
  216-state tabular agent, which sees binned queues and nothing else.
* **Throughput is the same for every controller.** At this demand the intersection is not
  saturated, so every arriving car eventually gets through. A good controller changes *when*
  cars leave, not *how many* leave. This matters for reward design (section 2).

## 2. Reward design under uneven traffic

North–South demand is 3× East–West, with the same total demand as balanced traffic.

| Controller | mean wait | max wait | starvation | throughput | NS queue | EW queue |
|---|---:|---:|---:|---:|---:|---:|
| Q-learning, congestion reward | 4.8 ± 0.3 | 36.0 ± 7.8 | 35.9 ± 8.0 | 280.2 ± 1.0 | 1.2 ± 0.2 | 1.1 ± 0.2 |
| Q-learning, throughput reward | 5.1 ± 0.7 | 41.6 ± 9.0 | 41.4 ± 9.0 | 279.9 ± 1.2 | 1.2 ± 0.5 | 1.2 ± 0.3 |
| Q-learning, balanced reward | **4.6 ± 0.0** | **29.0 ± 0.3** | **28.7 ± 0.4** | 279.7 ± 0.2 | 1.4 ± 0.0 | 0.9 ± 0.0 |
| Fixed-time (30 s) | 11.4 ± 1.4 | 50.5 ± 6.3 | 38.9 ± 0.5 | 275.5 ± 7.3 | 4.6 ± 0.8 | 0.9 ± 0.1 |
| Queue-based | 6.6 ± 0.4 | 29.1 ± 1.9 | 25.6 ± 2.8 | 277.3 ± 8.2 | 2.5 ± 0.2 | 0.6 ± 0.1 |

* **The throughput reward optimises a number that barely moves.** As in section 1,
  throughput is demand-limited. The reward only encodes that departures should happen
  sooner, and it says nothing about who waits. Its agents have the longest worst-case waits:
  max wait 41.6 s on average and above 40 s on 4 of 5 seeds (46.2, 48.4, 40.6 and 43.1 s).
* **The congestion reward** counts queued cars, but not how long each car has waited. Three
  of its 5 seeds still let a car wait about 40 s.
* **The balanced reward** adds an explicit term for the longest current wait. All 5 seeds
  converge to essentially the same policy, with max wait 28.8–29.4 s, and it has the best
  mean wait as well.
* All three Q-learning agents beat the queue-based rule on mean wait here (4.6–5.1 s vs.
  6.6 s). Its fixed threshold of 2 cars does not adapt to the imbalance, so it lets the
  heavy NS queue grow to 2.5 cars on average.
* **Lesson:** a reward that leaves out the thing you care about (fairness) will not protect
  it. The effect here is moderate rather than catastrophic: the minimum green and the
  decision interval limit how badly any policy can starve a road. Check metrics that are
  *not* in the reward. In the dashboard, the *Experiment Lab* tab lets you change the reward
  and its weights and re-run this comparison.

## 3. Rush hour (non-stationary demand)

NS demand peaks at 2.2× its base rate in the middle of the episode.

| Controller | mean wait | p95 wait | max wait | starvation | throughput | switches / h |
|---|---:|---:|---:|---:|---:|---:|
| Q-learning | 9.6 ± 0.7 | 28.8 ± 1.0 | 49.9 ± 5.1 | 43.1 ± 4.9 | 352.6 ± 0.8 | 183.5 ± 19.4 |
| Fixed-time (30 s) | 17.4 ± 2.3 | 57.8 ± 9.9 | 87.2 ± 12.1 | 40.0 ± 0.0 | 349.2 ± 6.2 | 102.0 ± 0.0 |
| Queue-based | 10.4 ± 1.0 | 29.2 ± 3.1 | 48.5 ± 5.0 | 40.9 ± 3.7 | 350.6 ± 6.7 | 212.7 ± 4.0 |

* Under heavier, time-varying demand the fixed-time plan breaks down, with a mean wait of
  17.4 s. Q-learning roughly halves it and is on par with the queue-based rule.
* The state does not contain the time of day or the arrival rate, so from the agent's point
  of view the environment is **non-stationary**. The same binned state means different
  things before, during and after the peak.
* During development, the greedy evaluations taken *during* training occasionally dropped
  sharply between two checkpoints on this scenario. The dashboard's *Training* tab shows these
  evaluations live. This is a limitation of the state design, not a bug to hide.

## 4. Exploration schedules (balanced traffic)

| ε schedule | mean wait | p95 wait | max wait | starvation | states visited |
|---|---:|---:|---:|---:|---:|
| Linear decay over 60 % (default) | 5.6 ± 0.7 | 18.4 ± 3.3 | 26.7 ± 4.9 | 23.2 ± 5.2 | 60 |
| Fast decay over 10 % | 5.7 ± 0.6 | 19.3 ± 2.1 | 28.3 ± 2.6 | 26.5 ± 1.6 | 54 |
| Constant ε = 0.3 | 5.7 ± 0.7 | 18.6 ± 2.9 | 27.5 ± 3.6 | 23.5 ± 4.1 | 62 |
| No exploration (ε = 0) | 6.4 ± 3.0 | 22.5 ± 11.7 | 32.2 ± 14.0 | 31.2 ± 13.9 | 55 |
| No exploration, pessimistic `q_init = −50` | 9.2 ± 3.0 | 32.9 ± 12.0 | 51.1 ± 17.3 | 41.4 ± 14.9 | 69 |

"States visited" is the mean, over training seeds, of how many of the 216 states were visited
at least once during training.

* With ε = 0, **4 of 5 seeds** learn a reasonable policy (mean wait 5.4 s). **Seed 4 gets
  stuck**: mean wait 10.7 s, max wait 52 s, worse than the fixed-time plan. The large CI is
  that one run.
* Pure greedy learning works as often as it does for two reasons:
  * **Optimistic initialisation.** Rewards are negative, so `Q = 0` makes every untried
    action look better than a tried one.
  * **Random tie-breaking.** Unvisited states pick a random action.

  Both still explore a little. The last row removes the optimism: with `q_init = −50`, a
  tried action immediately looks better than an untried one. Greedy learning then locks in
  early habits. The mean wait is 9.2 s, worse than the fixed-time plan, and 4 of 5 seeds
  land between 7.8 and 12.6 s. These agents visit *more* states (69) only because poor
  control lets queues grow into otherwise unseen bins.
* The exploring schedules are statistically indistinguishable at 300 episodes. Most states
  are visited rarely or never (about 55–62 of 216), because good control keeps queues short.
  The heat map in the *Policy & decisions* tab shows this directly.

## Limitations

* **Simulator.**
  * Single lane per approach, straight-through traffic only.
  * No turning movements, pedestrians or vehicle types.
  * Bernoulli arrivals with no platoons.
  * The car-following model is a simple constant-time-gap model chosen for transparency, not
    a calibrated one such as IDM or Krauss.
  * The absolute numbers are not predictions for any real intersection.
* **State.** Binned axis totals hide within-axis imbalance, approaching vehicles, exact
  counts and the time of day. The problem is a POMDP, and tabular Q-learning has no
  convergence guarantees for it.
* **Scale of evidence.**
  * 5 training seeds and 20 evaluation episodes per comparison.
  * The differences called "on par" above are within the noise.
  * Baseline parameters (30 s greens, threshold 2, max green 60 s) were not tuned per
    scenario. A tuned actuated controller would likely match or beat the tabular agent
    everywhere.
* **Hyperparameters.** α, γ and the bin edges came from a small sweep on balanced traffic and
  were not re-tuned for the other scenarios.

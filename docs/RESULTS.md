# Results

Every number on this page was produced by

```
uv run python scripts/run_experiments.py
```

The script runs in about 35 minutes on a laptop with all cores. Raw per-episode results are in
[`docs/results/*.csv`](results/), and the generated tables are in
[`docs/results/summary.md`](results/summary.md). Nothing here is estimated or hand-edited.

## Setup

* **Training.** 20 training seeds (0–19) × 300 episodes × 600 simulated seconds per variant,
  using the default hyperparameters (α = 0.2, γ = 0.95 per second, ε linear 1.0 → 0.05 over
  60 % of training) unless stated otherwise.
* **Junction.** Sections 1 to 6 use the plain crossroads, sections 7 and 8 the one with
  left-turn lanes, section 9 the T-junction, section 10 the pedestrian crossing and section 11
  two linked crossroads.
* **Evaluation.**
  * Every trained agent is evaluated **greedily** (ε = 0, no learning) on **20 held-out
    traffic episodes**.
  * The traffic comes from evaluation seed 2026, a different random stream from any
    training traffic.
  * Four rule-based controllers (five in section 11) are evaluated on exactly the same 20
    episodes.
* **Baselines.**

  | Controller | Rule | What it knows that the agent does not |
  |---|---|---|
  | Fixed-time | 30 s of green per road. An arbitrary, untuned plan. | – |
  | Queue-based | Switch when the red road has over 2 more halted cars than the green one, or when the green road has none. | Exact queue lengths (the agent sees bins) |
  | Fixed-time (Webster) | Fixed greens from [Webster's formula](../src/rl_traffic_lab/agents/baselines.py), the textbook design: 15/15 s balanced, 20/10 s uneven, 25/15 s rush hour. | The true average demand |
  | Max-pressure | Switch when the red road has over 1 more car than the green one, or when the green road has none. | Cars that are still moving |
  | Green wave (section 11) | Webster's plan at both lights, with the second light half a cycle later. | The true average demand and the distance between the lights |
* **Statistics.**
  * Q-learning rows show the mean over the 20 training seeds ± a 95 % Student-t CI across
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
| `mean_queue_ns`, `mean_queue_ew` | Mean number of halted vehicles on each road. |
| `switches_per_hour` | Phase changes per simulated hour. |
| `pedestrian_mean_wait`, `pedestrian_max_wait` | Section 10 only: mean and longest time from arriving at the kerb to stepping onto the crossing, including those still waiting at the end (s). |
| `second_light_wait` | Section 11 only: mean wait at the second light, over the cars that reached it (s). In section 11, all other waits cover the whole trip. |

## 1. Balanced traffic (congestion reward)

| Controller | mean wait | p95 wait | max wait | starvation | throughput | switches / h |
|---|---:|---:|---:|---:|---:|---:|
| Q-learning | 5.4 ± 0.1 | 17.8 ± 0.6 | 26.1 ± 1.1 | 23.7 ± 1.5 | 275.8 ± 0.1 | 213.8 ± 7.6 |
| Fixed-time (30 s) | 8.6 ± 0.3 | 31.9 ± 0.6 | 37.5 ± 1.0 | 37.0 ± 0.5 | 274.8 ± 7.0 | 102.0 ± 0.0 |
| Queue-based | 5.2 ± 0.3 | 16.7 ± 0.4 | 23.6 ± 1.5 | 19.5 ± 1.0 | 275.9 ± 7.0 | 229.2 ± 2.0 |
| Fixed-time (Webster) | 5.5 ± 0.2 | 19.8 ± 0.2 | **23.4 ± 0.9** | 22.0 ± 0.3 | 277.1 ± 6.9 | 180.0 ± 0.0 |
| Max-pressure | **4.5 ± 0.2** | 17.7 ± 0.5 | 32.1 ± 1.8 | 31.8 ± 1.8 | 276.9 ± 7.1 | 198.9 ± 5.3 |

* **The agent matches sensible simple rules. It does not beat them.** Its mean wait is level
  with a well-timed fixed plan (5.4 vs. 5.5 s) and slightly worse than the queue-based rule,
  which beats it on 18 of 20 training seeds by a small margin.
* **A weak baseline flatters the agent.** Against the 30 s plan its mean wait is 37 % lower.
  But 30 s is simply a poor choice at this demand: choosing the green time with a textbook
  formula gives the same improvement without any learning. An earlier version of this page
  only had the 30 s plan and led with that percentage.
* **What a controller can see matters.** Max-pressure is as simple as the queue-based rule,
  but it also counts the cars that are still moving. It has the lowest mean wait of all, and
  beats the agent on every seed. The price is a longer worst-case wait (32 s). The agent's
  state only contains halted cars, so it cannot learn this behaviour.
  [Section 5](#5-what-the-agent-can-see) lifts that restriction.
* **Throughput is the same for every controller.** At this demand the intersection is not
  saturated, so every arriving car eventually gets through. A good controller changes *when*
  cars leave, not *how many* leave. This matters for reward design (section 2).

## 2. Reward design under uneven traffic

North–South demand is 3× East–West, with the same total demand as balanced traffic.

| Controller | mean wait | max wait | starvation | throughput | NS queue | EW queue |
|---|---:|---:|---:|---:|---:|---:|
| Q-learning, congestion reward | 4.7 ± 0.1 | 34.3 ± 2.7 | 34.2 ± 2.8 | 280.1 ± 0.3 | 1.2 ± 0.1 | 1.1 ± 0.1 |
| Q-learning, throughput reward | 5.1 ± 0.2 | 46.4 ± 4.3 | 46.0 ± 4.3 | 280.1 ± 0.3 | 1.1 ± 0.1 | 1.4 ± 0.1 |
| Q-learning, balanced reward | 4.7 ± 0.0 | 28.9 ± 0.4 | 28.6 ± 0.4 | 279.7 ± 0.1 | 1.4 ± 0.0 | 0.9 ± 0.0 |
| Fixed-time (30 s) | 11.4 ± 1.4 | 50.5 ± 6.3 | 38.9 ± 0.5 | 275.5 ± 7.3 | 4.6 ± 0.8 | 0.9 ± 0.1 |
| Queue-based | 6.6 ± 0.4 | 29.1 ± 1.9 | 25.6 ± 2.8 | 277.3 ± 8.2 | 2.5 ± 0.2 | 0.6 ± 0.1 |
| Fixed-time (Webster) | 4.8 ± 0.3 | **27.2 ± 0.6** | 26.8 ± 0.5 | 280.4 ± 7.7 | 1.4 ± 0.2 | 1.0 ± 0.1 |
| Max-pressure | **4.1 ± 0.2** | 53.5 ± 6.0 | 53.5 ± 5.9 | 281.1 ± 8.6 | 0.8 ± 0.1 | 1.2 ± 0.1 |

* **The throughput reward optimises a number that barely moves.** As in section 1,
  throughput is demand-limited. The reward only encodes that departures should happen
  sooner, and it says nothing about who waits. Its agents have the longest worst-case waits
  of the three: 46.4 s on average, above 40 s on 18 of 20 seeds, and 65 s on the worst seed.
* **The congestion reward** counts queued cars, but not how long each car has waited. On 6 of
  its 20 seeds the average worst wait still exceeds 40 s.
* **The balanced reward** adds an explicit term for the longest wait. All 20 seeds end up
  with a max wait between 26 and 30 s, and it costs nothing: the mean wait is as low as with
  the congestion reward.
* **This is where learning helps most, but the margin is small.** All three agents beat the
  queue-based rule on every seed. Its threshold of 2 cars does not adapt to the imbalance, so
  it lets the heavy NS queue grow to 2.5 cars on average. With the balanced reward, the agent
  also beats the Webster plan's mean wait on all 20 seeds, by only 0.2 s, without having been
  told the demand.
* **Max-pressure shows the same trade-off from the other side.** It has the best mean wait and
  the worst fairness: a car on the quiet road waits up to 54 s.
* **Lesson:** a reward that leaves out the thing you care about (fairness) will not protect
  it. The effect here is moderate rather than catastrophic: the minimum green and the
  decision interval limit how badly any policy can starve a road. Check metrics that are
  *not* in the reward. In the dashboard, the *Experiment Lab* tab lets you change the reward
  and its weights and re-run this comparison.

## 3. Rush hour (non-stationary demand)

NS demand peaks at 2.2× its base rate in the middle of the episode.

| Controller | mean wait | p95 wait | max wait | starvation | throughput | switches / h |
|---|---:|---:|---:|---:|---:|---:|
| Q-learning | 9.7 ± 0.5 | 31.1 ± 3.1 | 52.4 ± 4.0 | 45.2 ± 3.8 | 351.7 ± 1.2 | 187.3 ± 4.6 |
| Fixed-time (30 s) | 17.4 ± 2.3 | 57.8 ± 9.9 | 87.2 ± 12.1 | 40.0 ± 0.0 | 349.2 ± 6.2 | 102.0 ± 0.0 |
| Queue-based | 10.4 ± 1.0 | 29.2 ± 3.1 | 48.5 ± 5.0 | 40.9 ± 3.7 | 350.6 ± 6.7 | 212.7 ± 4.0 |
| Fixed-time (Webster) | 8.5 ± 0.9 | 29.0 ± 3.0 | **41.9 ± 4.7** | 32.3 ± 0.5 | 355.6 ± 7.8 | 144.0 ± 0.0 |
| Max-pressure | **7.6 ± 0.9** | 25.1 ± 2.3 | 47.1 ± 4.0 | 41.4 ± 2.9 | 354.4 ± 7.3 | 190.8 ± 5.3 |

* **The agent is worse than a well-timed fixed plan here**, by 1.2 s on average and on all 20
  seeds. It does beat the queue-based rule on 17 of 20 seeds, by 0.7 s on average, and the
  30 s plan by a wide margin.
* The state does not contain the time of day or the arrival rate, so from the agent's point
  of view the environment is **non-stationary**. The same binned state means different
  things before, during and after the peak.
* **Training runs differ more here.** Mean waits range from 8.7 to 12.8 s between training
  seeds. The greedy evaluations taken *during* training can also drop sharply between two
  checkpoints; the dashboard's *Training* tab shows them live. This is a limitation of the
  state design, not a bug to hide. Section 5 shows how much of it can be fixed.

## 4. Exploration schedules (balanced traffic)

| ε schedule | mean wait | median seed | worst seed | p95 wait | max wait | states visited |
|---|---:|---:|---:|---:|---:|---:|
| Linear decay over 60 % (default) | 5.4 ± 0.1 | 5.4 | 6.7 | 17.8 ± 0.6 | 26.1 ± 1.1 | 60 |
| Fast decay over 10 % | 7.6 ± 4.5 | 5.4 | **48.5** | 27.1 ± 18.4 | 37.3 ± 21.1 | 57 |
| Constant ε = 0.3 | 5.5 ± 0.1 | 5.4 | 6.6 | 18.0 ± 0.6 | 26.6 ± 0.9 | 59 |
| No exploration (ε = 0) | 5.6 ± 0.6 | 5.3 | 10.7 | 19.2 ± 2.2 | 28.8 ± 2.7 | 56 |
| No exploration, pessimistic `q_init = −50` | 9.4 ± 1.2 | 9.4 | 13.6 | 33.4 ± 4.8 | 50.9 ± 7.0 | 70 |

"Median seed" and "worst seed" are mean waits. "States visited" is the mean, over training
seeds, of how many of the 216 states were visited at least once during training.

* **Exploration buys reliability, not a better typical result.** The median seed is the same
  for the first four schedules. The difference is in the failures: with little or no
  exploration, 1 seed in 20 goes badly wrong.
  * Fast decay: seed 8 ends with a mean wait of 48.5 s and a max wait of 229 s. The wide CI is
    that one run.
  * No exploration: seed 4 gets stuck at a mean wait of 10.7 s, worse than the 30 s plan.
* **Such failures are easy to miss.** With the 5 seeds of the first version of this page, fast
  decay looked as good as the default.
* Pure greedy learning works as often as it does for two reasons:
  * **Optimistic initialisation.** Rewards are negative, so `Q = 0` makes every untried
    action look better than a tried one.
  * **Random tie-breaking.** Unvisited states pick a random action.

  Both still explore a little. The last row removes the optimism: with `q_init = −50`, a
  tried action immediately looks better than an untried one. Greedy learning then locks in
  early habits. The mean wait is 9.4 s, and 12 of 20 seeds are worse than the 30 s plan. These
  agents visit *more* states (70) only because poor control lets queues grow into otherwise
  unseen bins.
* Most states are visited rarely or never (about 56–60 of 216), because good control keeps
  queues short. The heat map in the *Policy & decisions* tab shows this directly.

## 5. What the agent can see

The default agent only counts **halted** cars. When its green road is flowing freely, that road
looks empty, even with several cars about to reach the light. In this picture, the agent cannot
count the faded cars: East–West is busy, but it sees one halted car in total.

![Live Lab with the cars the agent cannot count faded out](images/sight.jpg)

Two settings change this:

* **`sees = all_cars`** counts every car before the stop line, moving or not. The bins, the 216
  states and the algorithm stay the same.
* **`learning_rate_schedule = visits`** shrinks α from 0.5 as 1 / n^0.8 with the n-th update of
  a state-action pair, down to 0.01. These values were chosen on a separate traffic seed (777).

Mean wait (s), 20 training seeds each, with the worst seed in brackets:

| Agent sees | Learning rate | Balanced | Uneven | Rush hour |
|---|---|---:|---:|---:|
| Halted cars | constant 0.2 (default) | 5.4 ± 0.1 (6.7) | 4.7 ± 0.1 (5.3) | 9.7 ± 0.5 (12.8) |
| Halted cars | shrinking | 5.2 ± 0.0 (5.3) | 4.6 ± 0.0 (4.7) | 9.0 ± 0.1 (9.7) |
| All cars | constant 0.2 | 4.6 ± 0.1 (5.0) | 4.2 ± 0.1 (4.4) | 8.5 ± 0.9 (15.9) |
| **All cars** | **shrinking** | **4.4 ± 0.0 (4.6)** | **4.1 ± 0.0 (4.2)** | **7.5 ± 0.3 (10.0)** |
| *Max-pressure* | *–* | *4.5* | *4.1* | *7.6* |
| *Fixed-time (Webster)* | *–* | *5.5* | *4.8* | *8.5* |

Average longest wait in an episode (s):

| Controller | Balanced | Uneven | Rush hour |
|---|---:|---:|---:|
| Q-learning, halted cars, constant α (default) | 26.1 ± 1.1 | 34.3 ± 2.7 | 52.4 ± 4.0 |
| Q-learning, all cars, shrinking α | 27.8 ± 0.7 | 33.6 ± 0.7 | 50.6 ± 2.5 |
| Max-pressure | 32.1 ± 1.8 | 53.5 ± 6.0 | 47.1 ± 4.0 |

* **Seeing more lowers the mean wait by 11–16 %.** With a constant α, counting moving cars
  helps on all 20 seeds for balanced and uneven traffic, and on 18 of 20 at rush hour.
* **A shrinking α mainly buys reliability.** With halted cars only, it lowers the mean wait by
  just 1–7 %, but the spread between seeds becomes 3 to 9 times smaller. A constant α keeps
  chasing the last few noisy outcomes.
* **They work best together at rush hour.** All cars with a constant α still has one failed run
  (15.9 s). With a shrinking α the worst seed is 10.0 s.
* **The improved agent draws level with max-pressure on mean wait.** The differences are 0.05 s
  or less in every scenario. It had to discover the rule from rewards, while max-pressure was
  written by hand.
* **On uneven traffic it is also much fairer**: its longest wait is 34 s on average, against
  53 s for max-pressure, at the same mean wait. At rush hour it is not (51 s against 47 s).
* **Lesson:** when an agent underperforms, first ask what it can see. No amount of training
  reveals information that is missing from the state.

The default stays at halted cars and a constant α, so that sections 1 to 4 and older saved runs
keep their meaning, and because the limitation is instructive. In the dashboard, the
*Experiment Lab* has a setting for it, and *Show what the controller sees* in the Live Lab fades
the cars a controller cannot count.

## 6. Before and after training

An untrained agent has an empty Q-table. Both actions always look equally good, so it chooses
KEEP or SWITCH at random at every decision. Mean wait (s), default agent, same 20 episodes:

| | Balanced | Uneven | Rush hour |
|---|---:|---:|---:|
| Untrained | 6.9 ± 0.4 | 13.7 ± 3.7 | 22.0 ± 4.4 |
| After 300 episodes | 5.4 ± 0.1 | 4.7 ± 0.1 | 9.7 ± 0.5 |
| Change | −22 % | −66 % | −56 % |

* **On balanced traffic, random switching is not bad.** It changes the light every 20 s on
  average, exactly as often as the well-timed Webster plan (5.5 s), only irregularly. It even
  beats the 30 s plan (8.6 s).
* **Training pays off when the roads differ.** Random switching gives both roads the same share
  of green. On uneven traffic, the busy road then backs up to the edge of the map.
* **Single episodes vary a lot.** On uneven traffic, the untrained agent's mean wait reaches
  43 s in the worst of the 20 episodes. On balanced traffic, it even beats a trained agent in
  5 % of the episodes.

The *Side by side* tab plays any two controllers on the same arrivals. Its first episode of
uneven traffic, shown in the README, is one of the untrained agent's bad days (33.5 s).

## 7. Left-turn lanes and a third phase

The second junction has left-turn lanes on the North–South road, with their own green arrow. As
many cars arrive as before, and one in four of those on that road turns left. The agent now
needs one car count per phase, so it has 1,944 states instead of 216.

![The junction with left-turn lanes during the green arrow](images/left-turns.jpg)

Mean wait (s), 20 training seeds each, with the worst seed in brackets. "Strongest" is the agent
from section 5 that sees all cars and has a shrinking learning rate:

| Controller | Balanced | Uneven | Rush hour |
|---|---:|---:|---:|
| Default agent, 300 episodes | 18.5 ± 2.5 (32.0) | 17.0 ± 3.0 (42.1) | 31.4 ± 4.4 (64.8) |
| Default agent, 1,000 episodes | 16.8 ± 2.7 (39.9) | 14.0 ± 1.0 (19.2) | 25.9 ± 0.7 (29.4) |
| Strongest agent, 300 episodes | 16.6 ± 1.8 (27.3) | 15.0 ± 1.4 (24.0) | 26.0 ± 1.7 (35.1) |
| Strongest agent, 1,000 episodes | 14.3 ± 1.9 (27.0) | 11.8 ± 0.3 (13.2) | 21.7 ± 1.4 (33.5) |
| *Fixed-time (Webster)* | ***13.4*** | *12.8* | ***20.9*** |
| *Max-pressure* | *14.3* | ***11.0*** | *29.4* |
| *Queue-based* | *21.6* | *18.0* | *38.7* |
| *Fixed-time (30 s)* | *26.6* | *29.0* | *37.2* |
| *Untrained agent* | *23.4* | *32.4* | *41.2* |

* **No controller wins everywhere.** The strongest agent is second on uneven traffic and at rush
  hour, and level with max-pressure for second place on balanced traffic. Webster's fixed plan
  leads twice, but it is told the true demand.
* **More states need more training.** Going from 300 to 1,000 episodes lowers the strongest
  agent's mean wait by 13–22 %. It visits about 720 of the 1,944 states on balanced traffic.
* **A typical run is better than the average, because a few runs fail badly.** On balanced
  traffic, the strongest agent's median seed is 12.7 s, and 12 of 20 seeds beat Webster. Three
  seeds each contain one episode with a mean wait of more than 100 s. At rush hour there is one
  such episode, on uneven traffic none. None of the rules ever exceeds 70 s.
* **Why it fails: the agent gets stuck.** Replaying all four failed episodes shows the same
  thing: it keeps the left-turn arrow green for minutes with few or no cars in that lane, while
  both roads are full. It had made only 5 to 25 decisions in such a jam during training, so its Q-values there are
  unreliable. Once the counts of both roads read "15+", the state hardly changes, and neither
  does the greedy choice.
* **Lesson:** a good average can hide rare, severe failures. Real signals have a maximum green
  time for this reason. This one has none, apart from the queue-based rule, which brings its
  own. Section 8 adds one.
* **A third phase is expensive.** Waits are roughly two to four times as long as at the
  crossroads for the same number of cars. Each phase costs at least 15 s, and it cannot be skipped when nobody
  wants to turn left.

## 8. A maximum green time

Can a simple safety rule prevent the failures of section 7? With `max_green`, the signal switches
by itself once a green has lasted that long, whichever controller is running. The limit is
active during training too.

**Choosing the limit.** 30, 45, 60 and 90 s were compared on other traffic (seed 777) and other
training seeds (100–119). All four prevented the stuck episodes, and 45 s had the lowest mean
wait over the three scenarios. The table below uses the held-out traffic of the other sections.

Mean wait (s), 1,000 episodes, 20 training seeds each, with the worst seed in brackets:

| Controller | Balanced | Uneven | Rush hour |
|---|---:|---:|---:|
| Default agent, no limit | 16.8 ± 2.7 (39.9) | 14.0 ± 1.0 (19.2) | 25.9 ± 0.7 (29.4) |
| Default agent, 45 s limit | 15.2 ± 0.3 (16.7) | 12.7 ± 0.2 (13.6) | 24.8 ± 0.7 (29.4) |
| Strongest agent, no limit | 14.3 ± 1.9 (27.0) | 11.8 ± 0.3 (13.2) | 21.7 ± 1.4 (33.5) |
| Strongest agent, 45 s limit | **12.2 ± 0.1** (12.6) | 11.6 ± 0.2 (12.8) | **20.8 ± 0.4** (23.0) |
| *Fixed-time (Webster), 45 s limit* | *13.4* | *12.8* | *20.9* |
| *Max-pressure, 45 s limit* | *14.3* | ***11.0*** | *29.4* |

* **The stuck episodes are gone.** Without the limit, 9 of the 2,400 evaluation episodes had a
  mean wait of more than 100 s (4 with the strongest agent, 5 with the default one). With the
  limit there are none, and the worst single episode is 46 s instead of 265 s.
* **The limit mainly helps the bad runs.** The typical (median) seed of the strongest agent
  improves by less than 1 s in every scenario. Seed by seed, its mean improvement is
  2.2 ± 1.9 s on balanced traffic. On uneven traffic (0.2 ± 0.3 s) and at rush hour
  (0.9 ± 1.3 s) it is within the noise.
* **The strongest agent now beats Webster's plan in all 20 seeds** on balanced and on uneven
  traffic. At rush hour the two are level (14 of 20 seeds). Max-pressure stays ahead on uneven
  traffic, where only 1 of 20 seeds beats it.
* **The rules hardly notice the limit.** They rarely or never hold a green for 45 s, so their
  results change by 0.1 s at most.
* **Lesson:** a learned controller does not have to handle every rare situation itself. A
  simple rule around it can limit the damage.

## 9. A T-junction

A side road from the East ends at the main road. Cars turn left and right, and the light has
three phases: North–South (with the right turn from the South), the left turn from the North,
and the side road. Each arm is as busy as at the crossroads, so a quarter fewer cars arrive in
total.

![The T-junction: two lanes per arm, and arrow lights for the turns](images/t-junction.jpg)

Mean wait (s), 1,000 episodes, 20 training seeds each, with the worst seed in brackets. The
45 s limit is the one from section 8; it was not tuned again for this junction:

| Controller | Balanced | Uneven | Rush hour |
|---|---:|---:|---:|
| Default agent | 12.6 ± 0.9 (18.6) | 10.3 ± 0.2 (11.1) | 15.7 ± 1.4 (27.0) |
| Default agent, 45 s limit | 11.9 ± 0.2 (12.9) | 10.2 ± 0.1 (10.6) | 15.0 ± 0.5 (17.6) |
| Strongest agent | 11.6 ± 0.7 (15.2) | 9.5 ± 0.1 (10.3) | 14.2 ± 0.5 (15.7) |
| Strongest agent, 45 s limit | 10.6 ± 0.1 (11.2) | 9.2 ± 0.1 (9.6) | 13.4 ± 0.2 (14.7) |
| *Max-pressure* | ***10.0*** | ***8.6*** | ***11.6*** |
| *Fixed-time (Webster)* | *11.2* | *10.7* | *14.6* |
| *Queue-based* | *12.1* | *13.8* | *18.1* |
| *Fixed-time (30 s)* | *23.2* | *24.9* | *37.4* |

The rules run without the limit here. At the left-turn junction it changed their results by
0.1 s at most.

* **Max-pressure wins everywhere.** Not one of the 240 trained agents beats it. The best agent
  comes within 6–16 % of it.
* **The strongest agent with the limit beats Webster's plan** in all 20 seeds on balanced and
  uneven traffic, and in 19 of 20 at rush hour.
* **The stuck episodes come back without the limit.** The default agent has three episodes
  with a mean wait of more than 100 s (the worst 253 s). With the limit, the worst episode of
  any agent is 42 s.
* **The limit helps a little, even where nothing gets stuck.** Seed by seed, it lowers the
  strongest agent's mean wait by 1.0 ± 0.6 s on balanced traffic, 0.3 ± 0.2 s on uneven
  traffic and 0.8 ± 0.5 s at rush hour.
* **Why max-pressure does so well here is not established.** One guess: it counts cars
  exactly, while the agent sees bins such as "3–5", and with fewer cars per phase than at the
  crossroads, those bins hide more of the difference between two roads. This was not tested.

## 10. A pedestrian crossing

A straight road has a zebra crossing with its own light, and cars and pedestrians take turns.
The cars are the balanced traffic of section 1 on two lanes. Pedestrians arrive at 0.02, 0.05
or 0.10 per second (72, 180 or 360 an hour) and walk across in 6 s. The agent's state counts
the cars on the road and the pedestrians waiting: 216 states, as at the crossroads.

![The pedestrian crossing: the walk light is green, and the cars wait at their stop lines](images/pedestrian-crossing.jpg)

Every agent here is the strongest one from section 5 (it sees moving cars, shrinking learning
rate), trained for 300 episodes on 20 seeds. Only the reward changes:

* **w_p = 1:** the congestion reward, where a waiting pedestrian counts as much as a queued car;
* **w_p = 3:** the same, but a pedestrian counts as three cars;
* **throughput:** rewards cars that cross the stop line, and nothing else.

The Webster plan gives the road 15 s and the pedestrians the minimum green of 10 s.

Medium demand (180 pedestrians an hour). Mean wait (s), and the worst episode's mean wait for
cars in brackets:

| Controller | Cars | Pedestrians | Pedestrians, longest wait |
|---|---:|---:|---:|
| Agent, w_p = 1, 45 s limit | 2.6 ± 0.1 (3.6) | 8.9 ± 0.3 | 26.4 ± 0.8 |
| Agent, w_p = 1 | 2.5 ± 0.0 (3.4) | 9.0 ± 0.3 | 26.5 ± 0.8 |
| Agent, w_p = 3 | 5.6 ± 2.0 (217.7) | 6.9 ± 0.2 | 19.6 ± 0.8 |
| Agent, throughput reward | 0.9 ± 0.1 (1.8) | 56.1 ± 8.0 | 164.2 ± 18.3 |
| *Max-pressure* | *1.1* | *19.1* | *68.5* |
| *Queue-based* | *3.5* | *6.9* | *18.8* |
| *Fixed-time (Webster)* | *3.5* | *9.3* | *24.1* |
| *Fixed-time (30 s)* | *9.1* | *11.7* | *38.0* |

Mean wait of cars / pedestrians (s) for each demand:

| Controller | Low | Medium | High |
|---|---:|---:|---:|
| Agent, w_p = 1, 45 s limit | 2.0 / 11.2 | 2.6 / 8.9 | 3.2 / 7.9 |
| Agent, w_p = 3 | 1.9 / 7.3 | 5.6 / 6.9 | 5.6 / 6.5 |
| Agent, throughput reward | 0.7 / 59.5 | 0.9 / 56.1 | 0.9 / 53.7 |
| *Max-pressure* | *0.7 / 30.6* | *1.1 / 19.1* | *1.7 / 13.0* |
| *Queue-based* | *1.9 / 7.1* | *3.5 / 6.9* | *4.3 / 7.0* |
| *Fixed-time (Webster)* | *3.5 / 9.7* | *3.5 / 9.3* | *3.5 / 9.2* |

* **A reward that ignores pedestrians makes them wait.** With the throughput reward, the
  agent gives the cars almost free passage (0.9 s), and pedestrians wait about a minute on
  average, and up to 326 s in one episode at high demand. This is the reward hacking of
  section 2 again: what the reward does not count, the agent does not serve.
* **Max-pressure has the same blind spot, for another reason.** It switches when the red side
  has at least two more waiting than the green side. A few pedestrians rarely outnumber the
  cars, so they wait until the road is empty: 31 s on average at low demand, and the longest
  wait of an episode averages 52–81 s.
* **w_p sets the trade-off, and it works as intended.** Going from w_p = 1 to w_p = 3 cuts the
  pedestrians' wait by 17–33 % and makes the cars wait longer. At high demand, the
  w_p = 3 agent makes the cars wait longer than Webster's plan in all 20 seeds, and the
  pedestrians wait less in all 20.
* **The stuck episodes come back, and the 45 s limit removes them again.** Without the limit,
  3 of 400 episodes at high demand (w_p = 1) and 4 of 400 at medium demand (w_p = 3) have a
  mean car wait of over 30 s, up to 218 s. The agent holds the pedestrians' green while the
  cars pile up, because it has reached a state it never visited in training and whose
  untouched value of 0 beats every learned one. With the limit, the worst episode of any seed
  is 4.1 s.
* **The agent with the limit beats Webster's plan for both** at medium and high demand: in 19
  and 20 of 20 seeds, cars and pedestrians both wait less. At low demand it beats it for cars
  only.
* **No controller is best for both.** The queue-based rule makes pedestrians wait less than
  the agent with w_p = 1 (in all 20 seeds), and cars wait longer (in 20 of 20 seeds at medium
  and high demand). On average, neither agent beats it on both counts at any demand. A reward that counts the waiting
  time of each person, not the number of people waiting, may be needed to see whether one can.
  This was not tried.
* **Uneven traffic is the same as balanced here.** There is no side road, so the uneven
  scenario has nothing to make uneven. Rush hour does apply (to the cars), but it was not
  measured.

## 11. Two linked crossroads

Two plain crossroads stand on one main road, 220 m apart. Cars that leave the first light reach
the second one about 16 s later, often in a group. The main road runs East–West here, and every
road that enters the network is as busy as at the plain crossroads.

![Two linked crossroads: a group of cars leaves the West light for the East light](images/linked-crossroads.jpg)

One agent runs both lights with one table of 216 states. Each light sees only its own roads and
decides on its own. All agents train for 300 episodes on 20 seeds.

Mean wait over the whole trip (s), and the mean wait of the worst seed in brackets:

| Controller | Balanced | Uneven | Rush hour |
|---|---:|---:|---:|
| Default agent | 7.0 ± 0.1 (7.4) | 8.7 ± 0.4 (11.0) | 18.9 ± 0.5 (21.7) |
| Strongest agent | 6.0 ± 0.3 (8.0) | **6.6 ± 0.1 (6.9)** | 15.2 ± 0.3 (16.7) |
| Strongest agent, 45 s limit | 5.9 ± 0.1 (6.1) | **6.6 ± 0.1 (6.9)** | 15.0 ± 0.2 (16.0) |
| *Max-pressure* | ***5.6 ± 0.3*** | ***6.5 ± 0.3*** | ***14.6 ± 1.9*** |
| *Green wave* | *6.6 ± 0.5* | *7.7 ± 1.2* | *16.3 ± 2.4* |
| *Queue-based* | *6.9 ± 0.3* | *10.8 ± 0.8* | *17.3 ± 2.2* |
| *Fixed-time (Webster)* | *10.7 ± 0.5* | *10.2 ± 1.0* | *19.1 ± 2.3* |
| *Fixed-time (30 s)* | *13.0 ± 0.4* | *28.6 ± 4.0* | *32.3 ± 3.2* |

Mean wait at the second light (s):

| Controller | Balanced | Uneven | Rush hour |
|---|---:|---:|---:|
| Strongest agent, 45 s limit | 3.4 | 1.8 | 3.4 |
| *Max-pressure* | *3.0* | *1.6* | *2.9* |
| *Green wave* | *0.2* | *0.1* | *0.7* |
| *Fixed-time (Webster)* | *12.5* | *4.5* | *8.3* |

* **Timing the two lights together is worth a lot.** The green wave is Webster's plan with a
  shifted clock and nothing else. It cuts Webster's mean wait by 38 % on balanced, 25 % on uneven
  and 14 % on rush-hour traffic, and cars hardly wait at the second light.
* **The strongest agent beats the green wave without being told about the other light.** With
  the 45 s limit, its mean wait is lower in 20 of 20 seeds in all three patterns. It does not
  produce a green wave: its cars still wait 2–3 s at the second light. It gains more elsewhere,
  because it reacts to the cars that are there, while the wave follows its clock.
* **Max-pressure is still slightly ahead of the average agent.** It beats 58 of the 60 runs with
  the limit, by 0.2 to 0.4 s. That is less than the variation between traffic days: the
  difference per episode is 0.2 ± 0.2 s on balanced and uneven traffic, and 0.4 ± 0.4 s at rush
  hour.
* **What the agent sees matters more here.** The default agent, which counts halted cars only,
  loses to the green wave in all 60 runs. It notices a group of cars only once they have stopped.
* **The stuck episodes come back here too.** Without the limit, 3 of the strongest agent's
  1,200 episodes have a mean wait of over 30 s (up to 49 s). In the two worst, the West light
  keeps the almost empty main road green while the side roads fill up with about 100 cars. The
  agent had hardly seen these states in training. In some of them it had never tried KEEP, whose
  untouched value of 0 then beats the learned value of SWITCH. With the limit, no episode
  exceeds 27 s, and the average hardly changes.
* **Tried without success: more information.** Before this study, three additions were tested
  with 6 seeds on separate traffic (seed 777): the state of the other light, the cars further
  back on the link, and a reward shared by both lights. None gave a clear gain in any pattern, and
  some were worse at rush hour. They are not part of the lab or of the script. A table with more
  states also needs more training, which was not tried.

## Limitations

* **Simulator.**
  * At most one lane per direction, and turning cars do not slow down.
  * Every lane has green in only one phase, and no phase can be skipped.
  * Pedestrians only at a mid-block crossing, all walking at the same speed; no vehicle types.
  * Bernoulli arrivals with no platoons, except between the two linked crossroads.
  * The linked crossroads have straight traffic only, one distance (220 m) and two lights.
  * The car-following model is a simple constant-time-gap model chosen for transparency, not
    a calibrated one such as IDM or Krauss.
  * The absolute numbers are not predictions for any real intersection.
* **State.** Binned axis totals hide within-axis imbalance, exact counts, the time of day and,
  by default, approaching vehicles. The problem is a POMDP, and tabular Q-learning has no
  convergence guarantees for it.
* **Scale of evidence.**
  * 20 training seeds and 20 evaluation episodes per comparison.
  * All agents meet the same 20 evaluation episodes, so "beats on n of 20 seeds" counts
    training runs, not traffic days.
  * The queue-based rule (threshold 2, max green 60 s) was not tuned. The max-pressure margin
    of 1 and its "green road is empty" rule were chosen on a separate traffic seed (777).
  * No baseline combines both strengths: a max-pressure rule with a maximum red time would
    probably keep the low mean wait without the long worst case.
* **Linked junctions.** Both lights share one table. A separate table for each light was not
  tried. The green wave has a fixed cycle taken from Webster's formula. A plan optimised for
  both lights at once could do better.
* **Hyperparameters.** α, γ and the bin edges came from a small sweep on balanced traffic and
  were not re-tuned for the other scenarios.

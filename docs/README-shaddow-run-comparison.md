# Shadow-run comparison: Jev vs two llama.cpp models as the drone's tactical judge

The drone flies a five-station obstacle course in MuJoCo using only its camera. About three
times a second, a judgment model answers three questions about what the camera sees: which
maneuver to commit to, how risky the situation is, and whether the rover it's chasing is truly
lost. This report compares three judges answering **the same 716 requests**, collected over 10
seeded flights of 65 s each:

| judge | what it is | where it runs |
|---|---|---|
| **jev** | TypeSafe's Jev (`jev-latest`, served as `jev-1.14.0`) | typesafe.ai API |
| **qwen3-coder-30b** | Qwen3-Coder-30B-A3B-Instruct, Q4_K_M (mixture of experts, ~3.3B active) | llama.cpp, Vulkan, Ryzen AI Max+ 395 on the LAN |
| **qwen3-4b-instruct** | Qwen3-4B-Instruct-2507, Q4_K_M (dense, no reasoning mode) | same llama.cpp host |

Run on 2026-12-01. All of the data is in `data/`, and every number here comes from
`analyze_shadow.py`.

## Summary

- **All three judges can fly the course.** 9 of 10 flights reached the end (77 m) and all 10
  got past the low beam. The only short flight, seed 3 with Jev flying, lost the rover in the
  pillar cluster at 50 m and never found it again.
- **With 3-4 flights per judge, the flight outcomes can't rank the judges.** Collision totals
  (Jev 6 over 4 runs, coder 3 over 3, 4B 1 over 3) are within run-to-run noise.
- **The local models agree with Jev's maneuver only 63-64% of the time** (95% CI 60-67%), and
  57% with each other. They agree when the situation is clear-cut: 91-95% on open paths, and
  97% (coder) at a full blockage. They disagree most when the path is partly blocked: 38-44%.
- **The local models pick the wrong side.** Jev's `gap_left`/`gap_right` picks point toward the
  more open side **95%** of the time. qwen3-coder-30b's do so only **30%** of the time: it
  mostly names the more blocked side. qwen3-4b-instruct almost never picks a side (8 of 716).
- **At the low beam, Jev chose `climb` 74/74 times, the coder 72/74, and the 4B 46/74.** The
  4B's misses were `reacquire` (23), mostly when the rover had been hidden behind the beam for
  over a second.
- **The local models are overconfident.** Their top probability is ≥0.99 on 69-77% of
  answers. Jev never went that high; its median is 0.66.
- **The flight code covers for bad answers.** Sideways slides are scaled by the room on the
  chosen side, `climb` is only acted on when the geometry allows it, and a 50 Hz reflex owns
  safety. So wrong-side calls cost little here. This course rewards *getting the climb right*
  much more than getting sides right.
- **Speed and cost.** The local models were faster and steadier: 0.42 s (4B) and 0.63 s (coder)
  per judgment, both with p90 under 0.7 s. Jev's median was 0.32 s, but its tail ran to 16 s on a
  congested home connection (see Limitations). Jev cost **$0.036** for the whole study (860,807
  input tokens); the local models cost nothing beyond the hardware.

## Method

### Shadow mode

`fake_typesafe.py --mode shadow` sits between the flight and the judges. The drone code and the
real `typesafe-sdk` are unchanged; the SDK is simply pointed at `http://127.0.0.1:8097` with a
fake key.

```
run.py ──SDK──▶ fake_typesafe (shadow) ──▶ primary judge     → its answer flies the drone
                                       ├──▶ Jev (if shadow)   → logged, live
                                       └──▶ local shadows     → answered after the flight
```

- **One judge flies each seed.** Primaries rotate: Jev on seeds 0, 3, 6, 9; qwen3-coder-30b
  on 1, 4, 7; qwen3-4b-instruct on 2, 5, 8. Only the primary's answers reach the flight code.
- **Every logged request is answered by all three judges**, so the decision comparisons are
  exactly paired (716 of 717 requests; the one gap is Jev's TLS timeout on seed 5).
- **Jev always answers live**, as primary or shadow. It runs remotely, so it can't slow the
  local GPU.
- **Local shadows answer after the flight**, one request at a time, on an idle GPU. Asking two
  local models live made them compete for the GPU: a 0.6 s judgment took about 3 s, past the
  1.5 s cutoff after which the flight code ignores a judgment. That would have crippled any
  flight a local model was flying. Answering afterwards keeps the comparison paired, and the
  latencies measured match what each model delivers when it's actually flying.
- **Local models are warmed up before each takeoff**, so a cold model load can't make a
  flight's first judgments stale.
- **Local answers are shaped like Jev's** (`local_judge.py`). Each question becomes one
  grammar-constrained, single-token llama.cpp request, and the probabilities come from logprobs.
  A Choice's `confidence` is its top probability, a Score's `score` is the probability-weighted
  level (0-2), and a Noul is P(true). The three questions are asked in parallel.

Flights are 65 s, paced to real time (`run.py` default), with `THRESHOLDS` unchanged from the
repo.

### Self-consistency check

After the flights, 10 requests from the logs were each sent 5 times to every judge, to measure
how often a judge disagrees with itself. Without that baseline, the agreement numbers can't be
interpreted.

### Reproducing

```bash
set -a && . ./.env && set +a              # real TYPESAFE_API_KEY, LLAMA_API_KEY
export LLAMACPP_URL=http://127.0.0.1:8080  # llama.cpp / llama-swap serving both models
.venv/bin/python compare_judges.py --seeds 0 1 2 3 4 5 6 7 8 9 --seconds 65 \
    --llama-models qwen3-coder-30b qwen3-4b-instruct --out data --self-check 10 --repeats 5
.venv/bin/python analyze_shadow.py --data data --figs docs/figures/shadow
```

About 22 minutes and $0.036 of Jev calls.

## Results

### Flights

![Furthest point reached per seed, colored by the judge that flew](figures/shadow/flights.png)

| seed | flying | furthest point (m) | past low beam | collisions | target in view | reflex in control | judgments |
|---|---|---|---|---|---|---|---|
| 0 | jev | 77.2 | yes | 1 | 90.5% | 8.6% | 50 |
| 1 | qwen3-coder-30b | 77.3 | yes | 1 | 92.1% | 11.9% | 61 |
| 2 | qwen3-4b-instruct | 77.2 | yes | 0 | 90.3% | 8.9% | 84 |
| 3 | jev | **50.1** | yes | 2 | 61.8% | 11.7% | 91 |
| 4 | qwen3-coder-30b | 77.2 | yes | 0 | 94.6% | 6.8% | 62 |
| 5 | qwen3-4b-instruct | 77.2 | yes | 0 | 89.2% | 11.9% | 86 |
| 6 | jev | 77.2 | yes | 1 | 89.5% | 15.3% | 64 |
| 7 | qwen3-coder-30b | 77.2 | yes | 2 | 80.0% | 16.4% | 68 |
| 8 | qwen3-4b-instruct | 77.3 | yes | 1 | 87.0% | 14.1% | 91 |
| 9 | jev | 77.3 | yes | 2 | 83.1% | 9.5% | 58 |

| flying | runs | furthest point, mean (range) | past low beam | whole course | collisions | target in view, mean |
|---|---|---|---|---|---|---|
| jev | 4 | 70.5 m (50.1-77.3) | 4/4 | 3/4 | 6 | 81.2% |
| qwen3-coder-30b | 3 | 77.2 m (77.2-77.3) | 3/3 | 3/3 | 3 | 88.9% |
| qwen3-4b-instruct | 3 | 77.2 m (77.2-77.3) | 3/3 | 3/3 | 1 | 88.8% |

**Seed 3** is the only flight that didn't finish. Jev answered every call on that seed within
2.2 s, so latency wasn't the cause. The drone lost the rover among the pillars at x≈50 m, and
for the last ~13 s Jev answered `reacquire` while `unseen_for_s` climbed to 14.8 s. The search
never found the rover. The main README describes the same risk in this cluster; in its run the
drone recovered. One such loss also pulls down Jev's mean for "target in view": without seed 3,
Jev's three runs average 87.7%, level with the local models.

With 3-4 flights per judge, there's no meaningful difference between the judges' flight
outcomes. Telling them apart would take far more seeds. The paired decision comparison below is
where the judges actually differ.

### How often the judges agree

| judge | agrees with Jev's maneuver | 95% CI (Wilson) | Jev's probability for that judge's pick when they disagree (median) |
|---|---|---|---|
| qwen3-coder-30b | 452/716 = **63%** | 60-67% | 0.07 |
| qwen3-4b-instruct | 458/716 = **64%** | 60-67% | 0.11 |

The two local models agree with each other on 410/716 = 57%. When a local model disagrees with
Jev, Jev typically gave that pick only a 7-11% probability, so these are real differences of
opinion, not near-ties.

**Self-consistency** (10 scenes × 5 repeats):

| judge | scenes where every repeat picked the same maneuver | risk spread (mean std. dev.) |
|---|---|---|
| jev | 10/10 | 0.028 |
| qwen3-coder-30b | 9/10 | 0.019 |
| qwen3-4b-instruct | 10/10 | 0.004 |

All three judges are close to deterministic. The 36-37% disagreement is therefore between the
judges, not noise inside any one of them.

**Agreement by situation:**

| situation | requests | coder agrees with Jev | 4B agrees with Jev |
|---|---|---|---|
| open path (0 sectors blocked) | 256 | 91% | 95% |
| partly blocked (1-4 sectors) | 386 | **38%** | **44%** |
| fully blocked (5 sectors) | 74 | 97% | 62% |
| target in view | 639 | 66% | 65% |
| target unseen ≥ 1 s | 77 | 43% | 55% |

The judges agree when the answer is obvious and split when it takes judgment. A partly blocked
path, where the question is which way around, is where agreement collapses.

![Confusion matrices: Jev's maneuver against each local model's, on the same requests](figures/shadow/confusion.png)

![Share of requests on which each judge chose each maneuver](figures/shadow/maneuvers.png)

| maneuver | jev | qwen3-coder-30b | qwen3-4b-instruct |
|---|---|---|---|
| hold_course | 386 (54%) | 363 (51%) | 490 (68%) |
| gap_left | 61 (9%) | 169 (24%) | 8 (1%) |
| gap_right | 111 (16%) | 25 (3%) | 0 (0%) |
| climb | 93 (13%) | 141 (20%) | 111 (16%) |
| brake | 17 (2%) | 0 (0%) | 0 (0%) |
| reacquire | 48 (7%) | 18 (3%) | 107 (15%) |

Each judge has its own habits:
- **Jev** uses all six maneuvers, favoring `gap_right`, which fits this course's layout.
- **qwen3-coder-30b** leans hard toward `gap_left`. 76 of Jev's 111 `gap_right` calls became
  `gap_left` from the coder, the opposite direction.
- **qwen3-4b-instruct** almost never steers around anything. Where Jev picks a side, it holds
  course (69 of Jev's `gap_right` calls) or calls `reacquire`.
- **Neither local model ever chose `brake`.**

### Does the chosen side match the scene?

The rubric says `gap_left` means "the left sectors show clearly more free space than the right",
so a side pick can be checked against the scene's own numbers. "More open" here is the side with
the larger summed range (`far_left + left` against `right + far_right`); near-ties within
0.5 m are left out.

| judge | gap picks toward the more open side |
|---|---|
| jev | **162/171 = 95%** |
| qwen3-coder-30b | **57/190 = 30%** |
| qwen3-4b-instruct | 2/8 = 25% (too few picks to judge) |

This is the clearest quality difference in the study. Jev reads the sector geometry correctly.
qwen3-coder-30b gets the direction wrong more often than chance would.

So why did coder-flown seeds still finish with few collisions? Because of how `run.py` executes
a gap maneuver. The sideways slide is scaled by the free room on the chosen side
(`2.6 m/s × min(1, room/4)`), so a pick toward the blocked side produces only a small drift.
The 50 Hz reflex, which overrides any judgment once something is within 2.2 m, catches the
rest. The repo's design principle, "code keeps the veto", is doing real work here.

### The low-beam decision

The decision that separates success from failure on this course is climbing over the low beam,
which spans the full corridor. 74 requests showed all five sectors blocked with at least twice
as much room above as straight ahead:

| judge | chose `climb` | chose something else |
|---|---|---|
| jev | **74/74** | — |
| qwen3-coder-30b | **72/74** | `reacquire` × 2 |
| qwen3-4b-instruct | 46/74 | `reacquire` × 23, `hold_course` × 5 |

19 of the 4B's 23 `reacquire` answers came when the rover had been hidden behind the beam for
at least a second. The 4B weighs "where did the rover go" above "there's a wall in front of me".
On the same scenes, Jev's P(target truly lost) ranged from 0.09 to 0.76. Even when it judged
the rover probably lost, Jev still chose to climb. The 4B still crossed the beam on all three of
its flights: once the rover reappears, `climb` wins again, and the flight code only climbs when
the geometry allows it.

### Risk and target-lost scores

![Risk score and P(target truly lost): each local model against Jev, on the same requests](figures/shadow/risk_lost.png)

| judge | risk: correlation with Jev | risk: mean abs. difference (0-2) | lost: correlation with Jev | lost: mean abs. difference | lost: same side of 0.5 as Jev |
|---|---|---|---|---|---|
| qwen3-coder-30b | 0.56 | 0.56 | 0.89 | 0.07 | 98% |
| qwen3-4b-instruct | 0.47 | 0.78 | 0.93 | 0.07 | 97% |

- **Target lost:** strong agreement. On the decision the flight code actually makes (lost if
  above `really_lost` = 0.5), the local models match Jev 97-98% of the time. The scatter shows
  why: the local models answer close to 0 or 1, while Jev gives graded values in between.
- **Risk:** weak agreement, and both local models rate risk higher than Jev. Most of their
  answers sit at the top of the scale (2.0) while Jev's centre around 1.0. That matters,
  because `risk_slow_down` = 1.45 bleeds speed and `override_risk` = 1.7 forces a re-decision.
  A local judge pinned at 2.0 triggers both nearly all the time. The thresholds in `tactics.py`
  were tuned for Jev's scale.

### Confidence

![Distribution of each judge's top maneuver probability](figures/shadow/confidence.png)

| judge | top probability, median | answers with top probability ≥ 0.99 |
|---|---|---|
| jev | 0.66 | 0% |
| qwen3-coder-30b | 1.00 | 77% |
| qwen3-4b-instruct | 1.00 | 69% |

Jev's probabilities are spread out and graded. The local models' probabilities come from
single-token logprobs at temperature 0, and they're nearly always all-or-nothing. A local model
saying p≥0.99 tells you much less than it seems: on those answers, Jev agreed with the coder
only 71% of the time (394/553) and with the 4B 77% of the time (379/493).

### Latency

![Seconds per judgment for each judge, log scale, with the 1.5 s stale cutoff](figures/shadow/latency.png)

| judge | median | p90 | max |
|---|---|---|---|
| jev | 0.317 s | 1.533 s | 16.049 s |
| qwen3-coder-30b | 0.629 s | 0.664 s | 0.747 s |
| qwen3-4b-instruct | 0.420 s | 0.440 s | 0.510 s |

A judgment is three questions asked in parallel.
- **Local models:** measured for the model alone, on an idle GPU over the LAN. A few very fast
  outliers (under 0.2 s) are repeated requests answered from llama.cpp's prompt cache.
- **Jev:** includes the internet round trip, measured while another large model download was
  saturating the home connection. Between 6% and 21% of Jev's calls per seed took longer than
  1.5 s. The worst were a failed call (a TLS handshake timeout after 30 s, seed 5), a 16 s stall
  (seed 1) and a 10.7 s stall (seed 0). Seeds 1 and 5 were flown by local models, so those two
  didn't touch a flight. Seed 0 was flown by Jev, and it still finished the course. On a quiet
  connection earlier the same day, Jev measured 0.166 s median and 0.19 s p90 (see
  `README-drone-race-benchmark-testing.md`).
- **The local models:** qwen3-coder-30b is held back by its `--parallel 2` setting (the third
  question waits for a free slot). qwen3-4b-instruct runs with `--parallel 3`.

### Cost

| | input tokens | cost at $42 per billion input tokens |
|---|---|---|
| Jev, 716 paired requests | 804,587 | $0.0338 |
| Jev, self-consistency check (50 calls) | 56,220 | $0.0024 |
| **total** | **860,807** | **$0.036** |

About 1,120 input tokens and $0.000047 per Jev judgment. Output tokens are free.

## What this means

1. **On this course, the outcome depends more on the flight code's guards than on the judge.**
   All three judges finish when the rover stays findable. The guards (room-scaled slides,
   climb-only-when-geometry-allows, the 50 Hz reflex) turn many bad calls into small detours.
2. **Jev is the better judge of the scene.** It matches the sector geometry 95% of the time,
   climbs at the beam every time, and gives graded probabilities and risk scores. Neither
   local model does all of that. qwen3-coder-30b is close on the low-beam climb, but its side
   choices are worse than random. qwen3-4b-instruct barely steers around anything.
3. **To use a local judge seriously, a few changes would help:**
   - recalibrate `risk_slow_down`/`override_risk` to the local models' risk scale
   - present the gap options in a way that doesn't invite a side bias (for example, state
     which side is more open)
   - for the coder, raise `--parallel` to 3
4. **Agreement without ground truth is only half the picture.** The geometry check works for
   side picks. Other questions, like when to brake or when the rover is really lost, have no
   such objective answer in the logs.

## Limitations

- **Few flights:** 10 seeds and 3-4 per judge, enough to compare decisions on 716 paired
  requests but not to rank flight outcomes.
- **The flying judge shapes the requests:** each flight's scenes depend on its primary's
  earlier answers, so the shadows never had to live with their own decisions. Rotating the
  primary is the only control for that.
- **Jev's latency** was measured on a congested home connection; see Latency.
- **Not measured on a quiet line:** the local models' latencies come from after-flight answers
  for shadows, and from live answers only when that model was flying. Both were on an idle GPU.
- **One prompt design:** the local models answer through `local_judge.py`'s one-token prompt
  format. Other prompts, or other models, could do better.
- **Jev's internals are unknown:** its `confidence` field isn't simply its top probability, and
  how it's computed isn't documented.

## Data files

| file | contents |
|---|---|
| `data/seed_0.json` … `data/seed_9.json` | one per seed: `seed`, `primary`, `judges`, `flight` (run.py metrics), and `exchanges[]`, each with the full `request` sent to the judges and `answers.{jev, qwen3-coder-30b, qwen3-4b-instruct}` (`status`, `elapsed_s`, `when`: live/after_flight, and the full `response`; local answers also carry the unrounded distributions) |
| `data/self_consistency.json` | 10 requests × 5 repeats × 3 judges, full responses |
| `data/shadow_stats.json` | every statistic in this report, as JSON |
| `data/shadow_analysis.md` | `analyze_shadow.py`'s raw output tables |
| `data/compare_run.log` | the batch run's progress log (git-ignored) |
| `docs/figures/shadow/*.png` | the figures above |

Code: `fake_typesafe.py` (shadow mode), `compare_judges.py` (batch runner), `analyze_shadow.py`
(statistics and figures), `local_judge.py` (llama.cpp judge). See also
`docs/README-drone-race-benchmark-testing.md` for the API analysis and earlier single-seed
tests.

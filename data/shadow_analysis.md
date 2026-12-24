## Flight outcomes

| seed | primary | furthest point (m) | past low beam | collisions | target in view | reflex in control | judgments |
|---|---|---|---|---|---|---|---|
| 0 | jev | 77.2 | yes | 1 | 90.5% | 8.6% | 50 |
| 1 | qwen3-coder-30b | 77.3 | yes | 1 | 92.1% | 11.9% | 61 |
| 2 | qwen3-4b-instruct | 77.2 | yes | 0 | 90.3% | 8.9% | 84 |
| 3 | jev | 50.1 | yes | 2 | 61.8% | 11.7% | 91 |
| 4 | qwen3-coder-30b | 77.2 | yes | 0 | 94.6% | 6.8% | 62 |
| 5 | qwen3-4b-instruct | 77.2 | yes | 0 | 89.2% | 11.9% | 86 |
| 6 | jev | 77.2 | yes | 1 | 89.5% | 15.3% | 64 |
| 7 | qwen3-coder-30b | 77.2 | yes | 2 | 80.0% | 16.4% | 68 |
| 8 | qwen3-4b-instruct | 77.3 | yes | 1 | 87.0% | 14.1% | 91 |
| 9 | jev | 77.3 | yes | 2 | 83.1% | 9.5% | 58 |

| primary | runs | furthest point, mean (min-max) | past low beam | whole course (≥75 m) | collisions, total | target in view, mean |
|---|---|---|---|---|---|---|
| jev | 4 | 70.5 (50.1-77.3) | 4/4 | 3/4 | 6 | 81.2% |
| qwen3-coder-30b | 3 | 77.2 (77.2-77.3) | 3/3 | 3/3 | 3 | 88.9% |
| qwen3-4b-instruct | 3 | 77.2 (77.2-77.3) | 3/3 | 3/3 | 1 | 88.8% |

716 of 717 requests were answered by all 3 judges.

## Maneuver agreement with Jev

| judge | agrees with Jev | 95% CI | Jev's own probability for that judge's pick, median (when they disagree) |
|---|---|---|---|
| qwen3-coder-30b | 452/716 = 63% | 60%-67% | 0.07 |
| qwen3-4b-instruct | 458/716 = 64% | 60%-67% | 0.11 |

The two local models agree with each other on 410/716 = 57%.

### Agreement with Jev by situation

| situation | requests | qwen3-coder-30b | qwen3-4b-instruct |
|---|---|---|---|
| fully blocked (5) | 74 | 97% | 62% |
| open (0 blocked) | 256 | 91% | 95% |
| partly blocked (1-4) | 386 | 38% | 44% |
| target in view | 639 | 66% | 65% |
| target unseen ≥1 s | 77 | 43% | 55% |

### Agreement with Jev by which judge was flying

| flying | requests | qwen3-coder-30b | qwen3-4b-instruct |
|---|---|---|---|
| jev | 265 | 61% | 62% |
| qwen3-coder-30b | 191 | 71% | 68% |
| qwen3-4b-instruct | 260 | 59% | 63% |

## How often each judge picks each maneuver

| maneuver | jev | qwen3-coder-30b | qwen3-4b-instruct |
|---|---|---|---|
| hold_course | 386 (54%) | 363 (51%) | 490 (68%) |
| gap_left | 61 (9%) | 169 (24%) | 8 (1%) |
| gap_right | 111 (16%) | 25 (3%) | 0 (0%) |
| climb | 93 (13%) | 141 (20%) | 111 (16%) |
| brake | 17 (2%) | 0 (0%) | 0 (0%) |
| reacquire | 48 (7%) | 18 (3%) | 107 (15%) |

## Risk and target-lost answers compared with Jev

| judge | risk: correlation with Jev | risk: mean abs. difference (0-2 scale) | target lost: correlation | target lost: mean abs. difference | target lost: same side of 0.5 (`really_lost`) |
|---|---|---|---|---|---|
| qwen3-coder-30b | 0.56 | 0.56 | 0.89 | 0.07 | 98% |
| qwen3-4b-instruct | 0.47 | 0.78 | 0.93 | 0.07 | 97% |

## Confidence of the maneuver answer

| judge | top-probability median | share of answers with top probability ≥ 0.99 |
|---|---|---|
| jev | 0.66 | 0% |
| qwen3-coder-30b | 1.00 | 77% |
| qwen3-4b-instruct | 1.00 | 69% |

## Latency per judgment

Measured at the shadow server for the same requests, all judges asked in parallel. Jev includes the internet round trip; the local models include the LAN hop to the llama.cpp host.

| judge | median | p90 | max |
|---|---|---|---|
| jev | 0.317 s | 1.533 s | 16.049 s |
| qwen3-coder-30b | 0.629 s | 0.664 s | 0.747 s |
| qwen3-4b-instruct | 0.420 s | 0.440 s | 0.510 s |

## The low-beam decision

Requests where all five sectors were blocked and there was at least twice as much room above as straight ahead: 74.

| judge | chose climb | chose something else |
|---|---|---|
| jev | 74/74 | - |
| qwen3-coder-30b | 72/74 | {'reacquire': 2} |
| qwen3-4b-instruct | 46/74 | {'reacquire': 23, 'hold_course': 5} |

Jev input tokens over the paired requests: 804,587 = $0.0338.

## Self-consistency (10 scenes, each asked 5 times)

| judge | scenes where every repeat picked the same maneuver | risk spread (mean std. dev.) |
|---|---|---|
| jev | 10/10 | 0.028 |
| qwen3-coder-30b | 9/10 | 0.019 |
| qwen3-4b-instruct | 10/10 | 0.004 |

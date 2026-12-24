# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A MuJoCo simulation where a Skydio X2 quadrotor (from MuJoCo Menagerie) chases a ground rover through a five-station obstacle course using only its onboard camera. A judgment model (TypeSafe's Jev, via `typesafe-sdk`) answers small tactical questions at ~2.5 Hz; everything time-critical is ordinary code. `site/` is a separate Next.js project page (it has its own `CLAUDE.md`/`AGENTS.md`).

## Setup and commands

There is no test suite, linter, or build step for the Python code. You verify a change by flying an episode, which prints one JSON metrics line per seed (collisions, `max_x_m`, `target_visible_pct`, `steps_reflex_pct`, Jev call stats).

```bash
./setup.sh                      # makes .venv, sparse-clones mujoco_menagerie/skydio_x2, symlinks assets/
cp .env.example .env            # set TYPESAFE_API_KEY (JEV_API_KEY also accepted)
set -a && . ./.env && set +a
export MUJOCO_GL=glfw           # or egl when headless

.venv/bin/python run.py --seconds 65 --seeds 1                        # Jev engaged (costs API calls)
.venv/bin/python run.py --no-jev --fast --seconds 65 --seeds 0 1 2    # ablation baseline: free, no key needed
.venv/bin/python run.py --seconds 65 --seeds 1 --video course.mp4     # + HUD video and course.mp4.tape.npy
TRACE=1 .venv/bin/python run.py ...                                   # print every judgment
.venv/bin/python replay.py course.mp4.tape.npy out.mp4 --from 12 --to 30   # re-render a tape: no physics, no API

# Tunnel experiment (partial result; Jev is the only navigator, no reflex)
.venv/bin/python make_tunnel.py                                # regenerates tunnel.xml
.venv/bin/python tunnel.py --speeds 8 --seconds 40 --workers 4 [--video t.mp4]
.venv/bin/python replay_tunnel.py <tape> <out.mp4>
```

`run.py` also takes `--hz` and `--budget` to override Jev's call rate and call cap. Scripts load `world.xml`/`tunnel.xml` by relative path, so run them from the repo root. Both XMLs `<include>` `mujoco_menagerie/skydio_x2/x2.xml`, so nothing runs until `setup.sh` has been run.

## Architecture

The control stack is layered by rate. Each layer lives in a different file:

| rate | layer | where |
|---|---|---|
| 500 Hz | geometric controller (quaternion attitude error, thrust-priority mixing, slew-limited) | `flight.Pilot` |
| 50 Hz | guidance + hard safety reflex; **always owns safety** | `run.Guidance` |
| 15 Hz | camera depth + segmentation → symbolic `scene` dict (no ground truth) | `flight.Eye.look` |
| ~2.5 Hz | tactical judgment, advisory only | `tactics.Tactician` |

- **`scene` is the contract** between perception and judgment: five forward range sectors, `path_ahead_m` (middle sectors only), the obstruction's top-edge height and whether that edge is visible, and target bearing, range and unseen time. `tactics.build_state` turns it into Jev's JSON state, and `Tactician._key` fingerprints it so an unchanged scene doesn't trigger a new call. If you add a decision Jev should make, the information has to be in the state. Jev never picked `climb` until vertical info was added.
- **`tactics.py` holds every Jev-facing knob**: `THRESHOLDS`, `AIRCRAFT`, `MISSION`, `MANEUVERS` rubrics, and `QUESTIONS` (`maneuver` Choice, `risk` Score, `target_truly_lost` Noul). Search behaviour is gated on the Noul, not on the Choice.
- **`Tactician` is asynchronous**: `offer(scene, now)` is non-blocking (queue of size 1, rate-limited, budget-gated on `attempts`, not on successful `calls`), a daemon worker thread calls `client.system_one(...)`, and `read(now)` returns the latest judgment plus its age. On failure it falls back to `DEFAULT` and resets `_last_key` so the scene gets re-asked. It must never crash the flight.
- **Code keeps the veto**: `decision_needed(scene)` decides whether to ask at all. Below `REFLEX_M` the reflex overrides Jev, and `climb` is refused unless the measured top edge is within the climb ceiling.
- **Real-time pacing matters**: `run.py` paces the sim to wall-clock by default. `--fast` is only fair for `--no-jev`. Otherwise the request queue saturates and Jev affects nothing.
- **Local model backend**: both tacticians build their client with `local_judge.make_client()`. With `JEV_BACKEND=llamacpp` that's `local_judge.LlamaCppClient` (stdlib-only) instead of `TypeSafeClient`. It turns each SDK question into a one-token, grammar-constrained llama.cpp request and rebuilds Jev-shaped answers from logprobs. It's configured by the `LLAMACPP_*` vars in `.env.example`. `local_judge.answers()` is the single place that shapes those answers, and both `system_one` and `fake_typesafe.py` use it, so any field a tactician reads has to come from there. Judgments must keep `source: "jev"` whatever the backend, because `run.py`, `tunnel.py` and `hud.py` silently ignore any other source. The backend goes in a separate `backend` field.
- **API logging and replay**: `TYPESAFE_WIRELOG=<file.jsonl>` logs every TypeSafe request and response body, through a custom SDK transport (`typesafe_wirelog.py`). `fake_typesafe.py` is a local fake of the API: `--mode replay` answers from those logs, and `--mode llamacpp` answers in Jev's response shape through `local_judge.LlamaCppClient.judge()`. Point the real SDK at it with `TYPESAFE_BASE_URL=http://127.0.0.1:8099 TYPESAFE_API_KEY=fake` to fly with no typesafe.ai calls. Details and results are in `docs/README-drone-race-benchmark-testing.md`. `--mode shadow` sends every request to Jev and to several llama.cpp models while one primary flies. `compare_judges.py` runs seeded batches of these into `data/seed_N.json`, and `analyze_shadow.py` produces the statistics and figures for `docs/README-shaddow-run-comparison.md`. Local shadow models answer after each flight, because asking them live makes them compete for the GPU and slows a local primary past the 1.5 s stale cutoff.
- `tunnel.py` + `tunnel_tactics.py` are a parallel, independent stack: `FastTactician` with pipelined workers, and two graded Score questions (steer, height) mapped straight onto the control command. Changes to `run.py`/`tactics.py` don't carry over automatically.
- `hud.py` draws the telemetry overlay. A video run saves a tape (`qpos`, `mocap`, depth, scene, judgment, telemetry per frame) that `replay*.py` re-renders. `site/data/flight.json` and `site/public/figures/` were exported from such a tape.

## Pitfalls already paid for (see README "Simulator bugs worth stealing")

Keep these in mind when you touch `flight.py`/`run.py`:
- MuJoCo `map znear/zfar` are fractions of `stat.extent`, not metres.
- Image-right is −y for a camera looking down +x, so bearing signs flip.
- Mask out the drone's own geoms, and identify the target by body, not geom.
- Filter obstacle pixels by height relative to the aircraft.
- Clamp desired vertical acceleration positive, because the aircraft can't thrust downward.
- Lateral motion uses a dead-reckoned position loop, not a held velocity.
- A lost target is tracked as a world-frame estimate differentiated over about 1 s.
- Latch heading setpoints once per camera frame.
- Keep the tracking FOV separate from the threat cone.

## Results claims

The README is careful about what the results show: the Jev result is a single run, and the baseline is "safe but stuck" at station 2. Don't overstate results in docs or commit messages.

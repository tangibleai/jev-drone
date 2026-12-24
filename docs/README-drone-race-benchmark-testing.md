# Drone course benchmark testing: Jev vs. a local llama.cpp judge

Notes from testing (2026-12-01) whether the Jev tactical layer can be swapped for an open
model on local hardware. Also covered: what the TypeSafe API actually sends and receives, and
which architecture decisions were made along the way.

Every flight here is a **single run on seed 1**. The main README warns that run-to-run
variance is large. Nothing below is a seed-matched comparison.

## Summary

| | no-model baseline | Jev (README) | **Jev (this test)** | **qwen3-coder-30b, local** |
|---|---|---|---|---|
| furthest point reached | 17.7 m (stuck at station 2) | 77.5 m | **77.3 m** | **77.3 m** |
| got past the low beam | no | yes | yes | yes |
| collisions | 0 | 0 | 2 | 0 |
| target kept in view | ~19% | 82% | 91.6% | 93.5% |
| time with the safety reflex in control | 65-71% | 9% | 5.7% | 6.7% |
| calls | — | 80 | 73 | 66 |
| median judgment latency | — | 0.11 s | 0.167 s | 0.60 s |
| cost | free | — | $0.00345 | free (own hardware) |

Both judges completed the whole course. A local model about 6x slower than Jev was still
fast enough here. The judgments that matter (climb at the low beam, thread the gate) fit
comfortably inside the 1.5 s cutoff for stale judgments (`stale_after_s`). The smallest model
tested, Qwen3-1.7B, was fast but useless (see below).

## Architecture decisions

### 1. A local judge as a stand-in client (`local_judge.py`)

Jev is a hosted, closed model. `typesafe-sdk` refuses to start without an API key, and it only
talks to TypeSafe's own `/v1/systemone` protocol. Its `TYPESAFE_BASE_URL` setting changes the
host, not the protocol. No official Jev weights exist on Hugging Face. A few third-party repos
use the name, with nothing to show they're connected to TypeSafe.

So `local_judge.LlamaCppClient` copies the one method the tacticians call,
`system_one(state, questions, *, model)`, on top of llama.cpp's OpenAI-compatible
`/v1/chat/completions`:

- Each question becomes **one request whose answer is exactly one token**, forced by a
  grammar: a letter for a `Choice` option, a digit for a `Score` level, `Y`/`N` for a `Noul`.
- The answer's distribution comes from `logprobs`: the probabilities of the allowed tokens,
  renormalized. From that it rebuilds the same fields Jev returns:
  `Choice.choice/.confidence/.probabilities`, `Score.score` (probability-weighted level index),
  and `Noul.noul` (P(true)).
- The three questions go out **in parallel**. Each prompt puts the fixed question text before
  the changing state, so llama.cpp's prompt cache reuses the fixed part. After warm-up, only
  ~240 new prompt tokens are processed per question.
- `enable_thinking: false` is passed so hybrid-reasoning models answer directly.
- It uses only the Python standard library (`urllib`), so nothing new to install.

It's turned on with environment variables, and the default path (real Jev) is unchanged:

```bash
JEV_BACKEND=llamacpp
LLAMACPP_URL=http://127.0.0.1:8080        # llama-server or llama-swap; /v1 optional
LLAMACPP_API_KEY=...                      # LLAMA_API_KEY also accepted
LLAMACPP_MODEL=qwen3-coder-30b            # name as the server lists it
```

Both `tactics.Tactician` (the course) and `tunnel_tactics.FastTactician` (the tunnel) pick it
up. The tunnel needs about 20 decisions/s, which no local model tested here can deliver.

### 2. Judgments must keep `source: "jev"`

The first local flight stalled at the low beam even though the model answered correctly 90
times. `steps_jev_acted_pct` was 0.0. Three places ignore any judgment whose `source` isn't
exactly `"jev"`: `run.py` (the gate that lets a judgment act), `tunnel.py`, and `hud.py`.
The local backend had relabeled its judgments `"llamacpp"`, which silently switched the model
off.

Fix: `source` stays `"jev"` for every backend, and a separate field
`backend: "typesafe" | "llamacpp"` records where the answer came from.

### 3. Wire logging inside the SDK client (`typesafe_wirelog.py`)

The SDK accepts a custom HTTP `transport`. With `TYPESAFE_WIRELOG=<file.jsonl>`, both
tacticians build their `TypeSafeClient` with a logging transport and with
`compression=False`, so request bodies are plain JSON instead of zstd. Each line is one
exchange: method, URL, status, elapsed time, headers (`authorization`/`cookie` redacted), and
both bodies parsed as JSON. Logs match `typesafe_wire*.jsonl`, which is in `.gitignore`.

### 4. Measure the model next to the server

Judgment latency measured across the internet turned out to be mostly network. Through a
remote tunnel (a cloud relay), even a do-nothing `/health` request took 1.4-3 s while the home
connection was saturated by model downloads. Over the LAN it took 6-130 ms. Model latency is
therefore measured on the llama.cpp host itself, and flights send their judgments over the LAN.

## Local model benchmark

Hardware: a Framework Desktop (Ryzen AI Max+ 395, 128 GB unified memory) running llama.cpp
(Vulkan backend) behind llama-swap.

Method (`bench_judge.py`):

- Scenes come from a free `--no-jev` flight, keeping only scenes where
  `decision_needed()` would trigger a call: 941 scenes, cached in `bench_scenes.json`.
- Duplicates are dropped by `Tactician._key`, the same fingerprint the Tactician uses to skip
  unchanged scenes: 91 distinct.
- 40 scenes are sampled evenly.
- Each judgment is timed exactly as a flight makes it: three questions in parallel through
  `LlamaCppClient`.
- The baseline gets stuck at the low beam, so the sample over-represents fully blocked scenes.

Results, measured on the llama.cpp host against `localhost`:

| model | median per judgment | p90 | first call | server prompt time / question | maneuvers chosen |
|---|---|---|---|---|---|
| Qwen3-1.7B Q4_K_M | 0.207 s | 0.247 s | 1.8 s | 161 ms (244 tokens) | `hold_course` 40/40 |
| Qwen3-Coder-30B-A3B Q4_K_M | 0.638 s | 0.648 s | 1.1 s | 313 ms (240 tokens) | climb 19, hold 10, gap_left 7, gap_right 2, reacquire 2 |

Findings:

- **Speed depends on active parameters.** Each judgment produces one token, so time is spent
  almost entirely reading the prompt. Qwen3-Coder-30B is a mixture-of-experts model with only
  ~3.3B active parameters, so a 4B dense model isn't automatically faster.
- **Qwen3-1.7B always picks the first option.** It chose `hold_course` everywhere, including
  `p=0.80` when all five sectors were blocked with 45 m of clear air above. It also answered
  `target_truly_lost=1.0` with the target in plain view. It isn't judging the scene, so it's
  unusable here.
- **Qwen3-Coder-30B answers sensibly.** It picks `climb` with p≈1.0 exactly when the path is
  fully blocked with room above, and `hold_course` when the path is open. Its probabilities
  are nearly all 0 or 1, so its confidence values tell you less than Jev's.
- **Some of the coder's latency is queuing.** It's served with `--parallel 2`, so the third
  question waits for a free slot: 0.64 s per judgment against 0.31 s per question.
  `--parallel 3` should bring it closer to the per-question time.
### Qwen3-4B-Instruct-2507 Q4_K_M (tested 2026-12-02)

The same benchmark (40 scenes, run on the llama.cpp host against localhost), repeated with all
three local models:

| model | median per judgment | p90 | first call (load) | server prompt time / question | maneuvers chosen |
|---|---|---|---|---|---|
| Qwen3-Coder-30B-A3B Q4_K_M | 0.622 s | 0.664 s | 0.5 s | 310 ms (239 tokens) | climb 21, hold 10, gap_left 7, gap_right 1, reacquire 1 |
| **Qwen3-4B-Instruct-2507 Q4_K_M** | **0.412 s** | **0.433 s** | 2.1 s | **354 ms** (240 tokens) | hold 14, reacquire 14, climb 12 |
| Qwen3-1.7B Q4_K_M | 0.211 s | 0.221 s | 1.6 s | 163 ms (244 tokens) | `hold_course` 40/40 |

- **The 4B is slower per question but faster per judgment.** It takes *longer* to read each
  question's prompt than the coder (354 against 310 ms), as expected from 4B dense parameters
  against ~3.3B active. It finishes a judgment 34% sooner only because llama-swap serves it with
  `--parallel 3`, so the three questions run at once, while the coder's `--parallel 2` makes one
  question wait.
- **It never chooses a side.** It never picked `gap_left`/`gap_right` on these scenes, and it
  picks `reacquire` far more often than the other judges. It agreed with the coder's maneuver on
  48% of scenes.

Direct flights (`JEV_BACKEND=llamacpp LLAMACPP_MODEL=qwen3-4b-instruct`, 65 s, judgments sent
over the LAN):

| seed | furthest point | past low beam | collisions | target in view | reflex in control | judgments | median / p90 latency |
|---|---|---|---|---|---|---|---|
| 1 | 77.2 m (whole course) | yes | 0 | 91.1% | 11.3% | 82 | 0.424 / 0.446 s |
| 2 | 77.3 m (whole course) | yes | 2 | 79.2% | 13.5% | 101 | 0.422 / 0.442 s |

The 4B flies the whole course too. The 10-seed shadow study
(`README-shaddow-run-comparison.md`) compares its decisions with Jev's request by request. It
climbed at the low beam less reliably than Jev or the coder (46/74 against 74/74 and 72/74),
and its rare side picks mostly pointed at the more blocked side.

## TypeSafe API analysis

Taken from 73 logged exchanges during the Jev flight (`typesafe_wire_seed1.jsonl`), plus
TypeSafe's public docs and OpenAPI spec (`https://api.typesafe.ai/openapi.json`, v0.2.0).

**Endpoints.** The API has exactly two: `GET /v1/models` and `POST /v1/systemone`.
Authentication is `Authorization: Bearer <key>`. The SDK sends `x-typesafe-sdk` and
`x-typesafe-runtime` headers, and compresses bodies with zstd by default.

**Request**, about 2.8 KB of JSON:

```json
{
  "state":     {"mission": "...", "aircraft": {...}, "observed": {<scene from flight.Eye>}},
  "model":     "jev-latest",
  "questions": {
    "maneuver":          {"type": "choice", "instructions": {...}, "criteria": {"hold_course": "...", ...}},
    "risk":              {"type": "score",  "instructions": "...", "criteria": ["clear and open", "...", "..."]},
    "target_truly_lost": {"type": "noul",   "instructions": "...", "criteria": {"true": "...", "false": "..."}}
  }
}
```

The questions travel as structured data: the Python objects' `model_dump()`. Nothing builds a
prompt on the client side, so the rubric text in `tactics.py` is exactly what the server
receives.

**Response:**

```json
{
  "model": "jev-1.14.0",
  "answers": {
    "maneuver": {"type": "choice", "choice": "climb", "confidence": 0.82,
                 "probabilities": {"hold_course": 0.0, "gap_left": 0.0, "gap_right": 0.01,
                                   "climb": 0.85, "brake": 0.04, "reacquire": 0.1}},
    "risk": {"type": "score", "score": 1.91, "confidence": 0.86,
             "legend": {"0": "clear and open", "1": "tight but manageable", "2": "about to hit something"},
             "probabilities": {"0": 0.01, "1": 0.07, "2": 0.92}},
    "target_truly_lost": {"type": "noul", "noul": 0.81}
  },
  "usage": {"input_tokens": 1116, "output_tokens": 102}
}
```

Observations:

- `jev-latest` resolved to `jev-1.14.0` on every call.
- `Choice.confidence` is not the top probability (0.82 against 0.85). It is `(p_max − 1/n)/(1 − 1/n)`,
  and Score confidence follows a similar rule; both match all 1,432 logged answers. See
  [What is known about Jev's internals](README-jev-internals-research.md#evidence-from-this-repo).
- `Score.score` is the probability-weighted level: 0.07·1 + 0.92·2 = 1.91. That's why the risk
  thresholds in `tactics.py` (1.45, 1.7) sit on a 0-2 scale.
- `Noul` returns only a probability: no confidence or distribution.
- The only TypeSafe-specific response header is `x-typesafe-request-id`. Nothing reports rate
  limits or balance.
- All 73 calls returned 200. Wire latency was 0.166 s median, 0.193 s p90, 0.282 s max. The
  first call of a process took 1.6 s to open the connection.
- Usage: about 1,125 input tokens per call (82,088 total). Output tokens are free.

**Billing.** No API reports balance, credits or spend; check those in the web console.
Pricing: $42 per billion input tokens, output free. A 65 s course flight costs about $0.003-0.004.
`THRESHOLDS["call_budget"]` (160 calls per episode) caps any one flight at about a cent.

## Fake TypeSafe server: test runs with no typesafe.ai calls

`fake_typesafe.py` is a local fake of the TypeSafe API, standard library only. The real SDK
and the drone code run unchanged; only the base URL points at localhost. Unlike
`JEV_BACKEND=llamacpp`, which swaps out the SDK client, this keeps the SDK in place, so its
request building, zstd compression, response checking and retries are all part of what gets
observed.

```bash
.venv/bin/python fake_typesafe.py --tape typesafe_wire_seed1.jsonl --port 8099 &
TYPESAFE_BASE_URL=http://127.0.0.1:8099 TYPESAFE_API_KEY=fake \
  .venv/bin/python run.py --seconds 20 --seeds 1
```

Setting `TYPESAFE_API_KEY=fake` is a safety net. If a request ever reached typesafe.ai, it
would be rejected with a 403, not billed.

What it does:

- **Endpoints:** `GET /v1/models` returns the real model list, captured from the live API.
  `POST /v1/systemone` accepts zstd, gzip or plain JSON bodies.
- **Errors:** missing key → 403 and an empty or invalid body → 422, using the same FastAPI-style
  `{"detail": ...}` bodies as the real API.
- **Replay mode** (the only mode so far):
  - It answers with the recorded Jev response whose request asked the same questions (same
    names, types and option keys) and whose `state.observed` is nearest.
  - "Nearest" is Euclidean distance over every numeric field, each scaled by its spread across
    the tape. `None` and booleans become their own features, so "target not visible" never
    matches "visible".
  - By default it waits as long as the matched real call took (`--delay recorded`), so timing
    in the control loop stays realistic. `--delay 0` answers immediately.
  - An unrecorded question set (for example the tunnel's) gets a 422, rather than an
    answer copied from a different question.
- **Logging:** every exchange goes to `--log` (default `typesafe_wire_fake.jsonl`) in the same
  format as `typesafe_wirelog.py`, plus a `replay` field `{source, line, distance}`. Response
  headers carry a `req_fake_NNNNNN` request ID, `x-fake-replay-line` and
  `x-fake-replay-distance`.

Test results:

| check | result |
|---|---|
| `/v1/models` through the SDK | `['jev-latest', 'jev-preview']` |
| no key / empty questions / unrecorded questions | 403 / 422 / 422, with real-style bodies |
| SDK with zstd compression on (its default) | decoded and answered, `request_id=req_fake_…` |
| **seed 1, 20 s** (the recorded flight) | 28 calls, all to `127.0.0.1:8099`. Client and server logs have identical bodies (28/28). Every replay distance was 0.00: the sim is deterministic, so with recorded delays it re-flew the recorded flight exactly. Past the low beam, 22.6 m, 1 collision |
| **seed 2, 30 s** (never recorded) | 46 replays, 0 exact matches, distance median 0.75, max 2.53. Fully blocked scenes got a recorded `climb` and 4-of-5 blocked got `gap_right`. Past the low beam, 36.4 m, 1 collision, target in view 93.6% |

Limits:

- Replay only knows situations the tape contains. Scenes far from anything recorded still get
  the nearest answer, and the distance in the log tells you how far it was stretched.
- Recording more seeds (`TYPESAFE_WIRELOG` on real flights, then passing several `--tape`
  files) widens its coverage.
- A **rules** mode (fixed hand-written answers) is planned but not built.

### llamacpp mode

```bash
LLAMACPP_URL=http://127.0.0.1:8080 .venv/bin/python fake_typesafe.py \
  --mode llamacpp --llama-model qwen3-coder-30b --port 8098 &
TYPESAFE_BASE_URL=http://127.0.0.1:8098 TYPESAFE_API_KEY=fake \
  .venv/bin/python run.py --seconds 65 --seeds 1
```

How it works:

- It answers through `local_judge.LlamaCppClient.judge()`, the same one-token,
  grammar-constrained questions the direct `JEV_BACKEND=llamacpp` path uses. `judge()` now
  accepts wire-format question dicts as well as SDK objects, and returns the raw distributions.
  `system_one()` is built on it.
- It formats the result exactly like Jev's response:
  - `choice`: `{choice, confidence, probabilities}`
  - `score`: `{score, confidence, legend, probabilities}`, with probabilities keyed `"0".."n"`
  - `noul`: `{noul}`
  - values rounded to 2 decimals, and `usage` taken from llama.cpp's token counts
- It differs from Jev in two places:
  - `confidence` is simply the top probability, because Jev's formula is unknown.
  - `model` reads `llamacpp/<model>`.
- It works for any question set, including the tunnel's, and any situation.
- If llama.cpp is unreachable or times out, the fake returns 502
  `{"detail": {"error_type": "upstream_error", ...}}`. An unanswerable question returns 422.
- The log entry adds a `llamacpp` field with the model and the unrounded distributions.

Test results with qwen3-coder-30b on the LAN host:

| check | result |
|---|---|
| fully blocked scene, through the SDK | `climb`, risk 2.0, 0.63 s |
| open scene | `hold_course`, risk 1.01, 0.64 s |
| tunnel questions (`steer`, `height`, `risk`) | answered: steer 1.96, height 3.34, risk 2.0. Replay mode returns 422 for these |
| **seed 1, 65 s course flight** | **whole course: 77.2 m, past the low beam, 1 collision, target in view 88.7%.** 64 calls, all 200, all to `127.0.0.1:8098`, 0 errors, median 0.68 s |
| direct `JEV_BACKEND=llamacpp` after the refactor | still works (`climb`, 0 errors) |

The flight result is close to the direct `JEV_BACKEND=llamacpp` flight (77.3 m, 0 collisions).
The extra ~0.08 s per judgment is the added local HTTP hop and zstd decoding. One seed per
configuration, so the 0 vs 1 collision difference doesn't mean anything.

## Reproducing

```bash
set -a && . ./.env && set +a
export MUJOCO_GL=egl

# Real Jev, logging every request and response (~$0.004)
TYPESAFE_WIRELOG=typesafe_wire_seed1.jsonl .venv/bin/python run.py --seconds 65 --seeds 1

# Local judge (free); llama.cpp reachable at LLAMACPP_URL
JEV_BACKEND=llamacpp LLAMACPP_MODEL=qwen3-coder-30b .venv/bin/python run.py --seconds 65 --seeds 1

# Latency/agreement benchmark on recorded scenes
.venv/bin/python bench_judge.py qwen3-coder-30b qwen3-1.7b --n 40
```

Run several seeds (`--seeds 0 1 2 3 4`) before drawing any comparison between judges.

## Files

| file | what it is |
|---|---|
| `local_judge.py` | llama.cpp stand-in for `TypeSafeClient.system_one` |
| `typesafe_wirelog.py` | logging HTTP transport for the SDK (`TYPESAFE_WIRELOG`) |
| `fake_typesafe.py` | local fake of the TypeSafe API: replays recorded Jev responses, or answers with llama.cpp |
| `typesafe_wire_fake*.jsonl` | fake server and client logs from the test flights (git-ignored) |
| `bench_judge.py` | latency and agreement benchmark on recorded decision scenes |
| `bench_scenes.json` | 941 decision scenes from a `--no-jev` flight (seed 1) |
| `bench_taco.jsonl` | raw results of the on-host benchmark |
| `bench_taco_4b.jsonl` | raw results of the on-host benchmark repeated with all three local models |
| `typesafe_wire_seed1.jsonl` | the 73 logged Jev exchanges from the course flight (git-ignored) |
| `typesafe_wire_smoke.jsonl` | the single test call that checked the logger works (git-ignored) |
| `jev_seed1_result.json` | the Jev flight's metrics line |

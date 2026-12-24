"""Benchmark judgment latency (and agreement) of local llama.cpp models on real scenes.

Scenes come from a free --no-jev flight of the course, keeping only the ones where
tactics.decision_needed() says a judgment would actually be requested. Each model
then judges the same scenes through local_judge.LlamaCppClient, exactly as the
Tactician would (three questions in parallel), one judgment at a time.

  set -a && . ./.env && set +a          # LLAMACPP_URL, LLAMACPP_API_KEY / LLAMA_API_KEY
  .venv/bin/python bench_judge.py qwen3-1.7b qwen3-coder-30b --n 40

Reports per model: wall-clock latency per judgment (median / p90 / max, measured
client-side so it includes the network), server-side prompt and generation time
from llama.cpp's `timings`, and how often each model's maneuver matches the first
model's. Scenes are cached in bench_scenes.json; pass --refresh to re-fly.
"""
import argparse, json, os, statistics, time
from collections import Counter
import numpy as np

SCENES = "bench_scenes.json"


def collect(seconds, seed):
    import flight, run
    from tactics import decision_needed
    got, orig = [], flight.Eye.look

    def look(self, *a, **k):
        s = orig(self, *a, **k)
        if s and decision_needed(s):
            got.append(json.loads(json.dumps(s, default=float)))
        return s

    flight.Eye.look = look
    try:
        run.episode(seed=seed, seconds=seconds, use_jev=False, realtime=False)
    finally:
        flight.Eye.look = orig
    return got


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def bench(model, scenes, warmup):
    import local_judge
    from tactics import QUESTIONS, build_state
    c = local_judge.LlamaCppClient()
    timings, post = [], c._post

    def capture(body):
        r = post(body)
        timings.append(r.get("timings", {}))
        return r

    c._post = capture
    for s in scenes[:warmup]:                       # loads the model and warms the prompt cache
        c.system_one(state=build_state(s), questions=QUESTIONS, model=model)
    timings.clear()
    lat, picks = [], []
    for s in scenes:
        t0 = time.perf_counter()
        r = c.system_one(state=build_state(s), questions=QUESTIONS, model=model)
        lat.append(time.perf_counter() - t0)
        picks.append(r.answers["maneuver"].choice)
    c.close()
    pp = [t["prompt_ms"] for t in timings if "prompt_ms" in t]
    pn = [t["prompt_n"] for t in timings if "prompt_n" in t]
    gen = [t["predicted_ms"] for t in timings if "predicted_ms" in t]
    return {"lat": lat, "picks": picks,
            "prompt_ms": pp, "prompt_n": pn, "gen_ms": gen}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+")
    p.add_argument("--n", type=int, default=40, help="scenes per model")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--seconds", type=float, default=65.0, help="length of the scene-collecting flight")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--refresh", action="store_true")
    a = p.parse_args()

    if a.refresh or not os.path.exists(SCENES):
        scenes = collect(a.seconds, a.seed)
        json.dump(scenes, open(SCENES, "w"))
    else:
        scenes = json.load(open(SCENES))
    from tactics import Tactician                   # keep only materially new scenes, as the
    seen, uniq = set(), []                          # Tactician would (it skips unchanged ones)
    for sc in scenes:
        k = Tactician._key(sc)
        if k not in seen:
            seen.add(k); uniq.append(sc)
    print(f"{len(scenes)} decision scenes, {len(uniq)} distinct by Tactician._key")
    scenes = uniq
    idx = np.linspace(0, len(scenes) - 1, min(a.n, len(scenes))).astype(int)
    pool = [scenes[i] for i in idx]
    print(f"judging {len(pool)} per model\n")

    res = {}
    for m in a.models:
        res[m] = bench(m, pool, a.warmup)
    ref = res[a.models[0]]["picks"]
    print(f"{'model':<20}{'median':>8}{'p90':>8}{'max':>8}{'/s':>7}  {'srv prompt':>11}{'toks':>6}{'gen':>7}  agree  maneuvers")
    for m, r in res.items():
        lat = r["lat"]
        med = statistics.median(lat)
        srv = f"{statistics.median(r['prompt_ms']):.0f}ms" if r["prompt_ms"] else "-"
        toks = f"{statistics.median(r['prompt_n']):.0f}" if r["prompt_n"] else "-"
        gen = f"{statistics.median(r['gen_ms']):.0f}ms" if r["gen_ms"] else "-"
        agree = sum(x == y for x, y in zip(r["picks"], ref)) / len(ref)
        counts = dict(Counter(r["picks"]))
        print(f"{m:<20}{med:>7.3f}s{pct(lat, .9):>7.3f}s{max(lat):>7.3f}s{1 / med:>7.1f}  "
              f"{srv:>11}{toks:>6}{gen:>7}  {agree:>5.0%}  {counts}")
    print("\nlatency = one full judgment (3 questions in parallel), measured client-side incl. network."
          "\nsrv prompt / toks / gen = llama.cpp server timings per question request (median)."
          "\nagree = share of scenes whose maneuver matches the first model's.")

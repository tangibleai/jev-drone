"""Fly the course over many seeds with real Jev and a llama.cpp judge answering side by side.

Each seed starts fake_typesafe.py in shadow mode and flies run.py against it. Every
judgment request goes to real Jev (typesafe.ai) AND to every llama.cpp model; the
primary's answer flies the drone, the others are only logged.

Local models share one GPU, so asking them live would slow a local primary down (two
models x three questions at once took a 0.6 s judgment to ~3 s, past the 1.5 s stale
cutoff). So only the primary and Jev (remote, no contention) answer live; after each
flight, every local shadow answers every logged request one at a time on an otherwise
idle GPU ("when": "after_flight"). Primaries rotate through
the judges across seeds by default (jev, then each model in order), so every judge flies
some runs and is shadowed in the rest.

  set -a && . ./.env && set +a       # real TYPESAFE_API_KEY, LLAMACPP_URL, LLAMA(CPP)_API_KEY
  .venv/bin/python compare_judges.py --llama-models qwen3-coder-30b qwen3-4b-instruct

Writes data/seed_<N>.json per seed:
  {"seed", "primary", "judges", "seconds", "started", "flight": <run.py metrics>,
   "exchanges": [{"i", "t_s", "primary", "request",
                  "answers": {"jev":   {"status", "elapsed_s", "started_after_s", "response"},
                              "<model>": {..., "llamacpp": {"model", "distributions"}}, ...}}]}
and, unless --self-check 0, data/self_consistency.json: the same scenes asked
--repeats times to each judge, to see how much each one disagrees with itself.

The flight process only ever sees TYPESAFE_API_KEY=fake. The real key stays in the
shadow server's environment.
"""
import argparse, datetime, json, os, subprocess, sys, time, urllib.request
import fake_typesafe as F, tactics

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


def wait_ready(port, proc, timeout=30):
    url = f"http://127.0.0.1:{port}/v1/models"
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"shadow server exited: {proc.stdout.read()}")
        try:
            req = urllib.request.Request(url, headers={"Authorization": "Bearer fake"})
            with urllib.request.urlopen(req, timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.3)
    raise RuntimeError("shadow server did not become ready")


def count_lines(path):
    try:
        with open(path) as f:
            return sum(1 for _ in f)
    except FileNotFoundError:
        return 0


def fly(seed, primary, a):
    pairs = os.path.join(a.out, f".seed_{seed}.pairs.jsonl")
    if os.path.exists(pairs):
        os.remove(pairs)
    srv = subprocess.Popen([PY, "fake_typesafe.py", "--mode", "shadow", "--primary", primary,
                            "--llama-model", *a.llama_models, "--port", str(a.port),
                            "--pair-log", pairs, "--log", "", "--live", "jev"],
                           cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        wait_ready(a.port, srv)
        warm_up(a)
        flight_env = {k: v for k, v in os.environ.items()
                      if k not in ("JEV_BACKEND", "TYPESAFE_WIRELOG", "TYPESAFE_REAL_API_KEY")}
        flight_env.update(TYPESAFE_BASE_URL=f"http://127.0.0.1:{a.port}", TYPESAFE_API_KEY="fake")
        flight_env.setdefault("MUJOCO_GL", "egl")
        started = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
        out = subprocess.run([PY, "run.py", "--seconds", str(a.seconds), "--seeds", str(seed)],
                             cwd=HERE, env=flight_env, capture_output=True, text=True)
        lines = [l for l in out.stdout.splitlines() if l.startswith("{")]
        if out.returncode or not lines:
            raise RuntimeError(f"run.py failed for seed {seed}:\n{out.stdout[-2000:]}\n{out.stderr[-2000:]}")
        metrics = json.loads(lines[-1])
        want = metrics.get("jev", {}).get("attempts", 0)
        t0 = time.time()                            # let in-flight shadow calls land
        while count_lines(pairs) < want and time.time() - t0 < 30:
            time.sleep(0.5)
        time.sleep(1.0)
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=5)
        except subprocess.TimeoutExpired:
            srv.kill()
    recs = sorted((json.loads(l) for l in open(pairs)), key=lambda r: r["i"]) if os.path.exists(pairs) else []
    t_first = recs[0]["t"] if recs else 0.0
    for r in recs:
        r["t_s"] = round(r.pop("t") - t_first, 3)
        for res in r["answers"].values():
            res["when"] = "live"
    fill_deferred(recs, a)
    doc = {"seed": seed, "primary": primary, "judges": ["jev", *a.llama_models], "seconds": a.seconds,
           "jev_model_requested": "jev-latest", "started": started, "flight": metrics, "exchanges": recs}
    path = os.path.join(a.out, f"seed_{seed}.json")
    with open(path, "w") as f:
        json.dump(doc, f, indent=1)
    if os.path.exists(pairs):
        os.remove(pairs)
    return doc


def warm_up(a):
    """Load every local model before takeoff, so a cold model load can't make the opening
    judgments of a flight stale."""
    scene = json.load(open(os.path.join(HERE, "bench_scenes.json")))[0]
    req = {"state": tactics.build_state(scene), "model": "jev-latest",
           "questions": {k: q.model_dump() for k, q in tactics.QUESTIONS.items()}}
    for m in a.llama_models:
        F.LlamaAnswerer(None, m).answer(req, time.time())


def fill_deferred(recs, a):
    """Ask every local model that wasn't live each logged request, sequentially."""
    for m in a.llama_models:
        missing = [r for r in recs if m not in r["answers"]]
        if not missing:
            continue
        judge = F.LlamaAnswerer(None, m)
        judge.answer(missing[0]["request"], time.time())          # load the model and warm the cache
        for r in missing:
            r["answers"][m] = {**F.timed(judge, r["request"]), "when": "after_flight"}


def self_check(a):
    """Ask the same few scenes repeatedly, straight to each judge (no flight)."""
    judges = F.make_judges(a.llama_models)
    reqs = []
    for seed in a.seeds:                            # spread the picks over seeds and scene types
        p = os.path.join(a.out, f"seed_{seed}.json")
        if os.path.exists(p):
            ex = json.load(open(p))["exchanges"]
            reqs += [e["request"] for e in ex[:: max(1, len(ex) // 2)][:2]]
    reqs = reqs[:a.self_check]
    results = []
    for k, req in enumerate(reqs):
        row = {"scene": k, "request": req}
        for name, j in judges.items():
            row[name] = []
            for _ in range(a.repeats):
                res = F.timed(j, req)
                row[name].append({k: res[k] for k in ("status", "elapsed_s", "response")})
        results.append(row)
        print(f"  self-check scene {k + 1}/{len(reqs)}", flush=True)
    with open(os.path.join(a.out, "self_consistency.json"), "w") as f:
        json.dump({"repeats": a.repeats, "judges": list(judges), "scenes": results}, f, indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--primaries", nargs="+", default=None,
                   help="judges cycled over the seeds in order (default: jev, then each --llama-models)")
    p.add_argument("--seconds", type=float, default=65.0)
    p.add_argument("--llama-models", nargs="+", default=[os.environ.get("LLAMACPP_MODEL", "qwen3-coder-30b")])
    p.add_argument("--port", type=int, default=8097)
    p.add_argument("--out", default="data")
    p.add_argument("--self-check", type=int, default=10, help="scenes for the self-consistency check (0 = skip)")
    p.add_argument("--repeats", type=int, default=5)
    a = p.parse_args()
    a.primaries = a.primaries or ["jev", *a.llama_models]

    if not F.real_key():
        sys.exit("set the real TYPESAFE_API_KEY (e.g. set -a && . ./.env && set +a)")
    if not os.environ.get("LLAMACPP_URL"):
        sys.exit("set LLAMACPP_URL")
    os.makedirs(os.path.join(HERE, a.out), exist_ok=True)
    a.out = os.path.join(HERE, a.out)

    for k, seed in enumerate(a.seeds):
        primary = a.primaries[k % len(a.primaries)]
        t0 = time.time()
        doc = fly(seed, primary, a)
        m = doc["flight"]
        bad = sum(1 for e in doc["exchanges"] for r in e["answers"].values() if r.get("status") != 200)
        print(f"seed {seed} primary={primary:<17} max_x={m['max_x_m']:5.1f} crossed={m['crossed_barrier']!s:<5} "
              f"collisions={m['collisions']} visible={m['target_visible_pct']}% "
              f"pairs={len(doc['exchanges'])} non200={bad} ({time.time() - t0:.0f}s)", flush=True)
    if a.self_check:
        self_check(a)
    print("done", flush=True)

"""A local fake of the TypeSafe API, for watching the architecture without typesafe.ai calls.

The real SDK and the drone code run unchanged; only the base URL points here:

  .venv/bin/python fake_typesafe.py --tape typesafe_wire_seed1.jsonl --port 8099 &
  TYPESAFE_BASE_URL=http://127.0.0.1:8099 TYPESAFE_API_KEY=fake \
    .venv/bin/python run.py --seconds 20 --seeds 1

Two modes:

  replay    Answer each POST /v1/systemone with a recorded Jev response from a wire log
            written by typesafe_wirelog.py (TYPESAFE_WIRELOG): the one whose request asked
            the same questions and whose `state.observed` is nearest to the incoming one.
            "Nearest" means Euclidean distance over every numeric field in `observed`, each
            scaled by its spread across the tape. None and booleans become their own
            features, so "target not visible" never matches "visible". The answers are real
            Jev output, but only for situations that were recorded.

  llamacpp  Answer with a local model through llama.cpp, using local_judge.py's
            one-token, grammar-constrained questions, and shape the result like Jev's
            response. Works for any question set (the tunnel's too) and any situation.
            Differences from Jev: `confidence` is simply the top probability (Jev uses
            (p_max - 1/n) / (1 - 1/n)), and `model` reads "llamacpp/<model>".

  shadow    Send every request to the real TypeSafe API (with this server's own key,
            from $TYPESAFE_REAL_API_KEY or $TYPESAFE_API_KEY) AND to every --llama-model.
            --primary ('jev' or a model name) picks whose answer goes back to the client
            and so flies the drone; the others only get logged and never delay the
            response. --pair-log gets one JSON line per request with every judge's
            response, status and latency. Used by compare_judges.py.

  .venv/bin/python fake_typesafe.py --mode llamacpp --llama-model qwen3-coder-30b &
            (LLAMACPP_URL and LLAMACPP_API_KEY / LLAMA_API_KEY from the environment)

Wire format, copied from the real API (see docs/README-drone-race-benchmark-testing.md):
  GET  /v1/models      -> {"models": [{"name", "description", "release_date"}, ...]}
  POST /v1/systemone   {"state", "model", "questions"} -> {"model", "answers", "usage"}
  errors               FastAPI style: 403 {"detail": {"error_type", "message"}},
                       422 {"detail": [{"type", "loc", "msg", ...}]}
Request bodies may be zstd- or gzip-compressed (the SDK sends zstd by default).

Every exchange is appended to --log in typesafe_wirelog.py's JSON-lines format, plus a
"replay" field naming the tape line used and its distance, so a fake run can be compared
line by line with a real one; in llamacpp mode the extra field is "llamacpp", with the
model and the unrounded distributions. Response headers carry x-fake-mode, plus
x-fake-replay-line and x-fake-replay-distance when replaying.
"""
import argparse, gzip, itertools, json, math, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import local_judge, typesafe_wirelog

try:
    from compression import zstd                # Python 3.14+
except ImportError:                             # pragma: no cover
    zstd = None

MODELS = {"models": [
    {"name": "jev-latest", "description": "The latest iteration of TypeSafe's System One Model: Jev",
     "release_date": "2026-10-22T02:00:00+00:00"},
    {"name": "jev-preview", "description": "Preview the next version of Jev before it gets promoted to "
     "jev-latest. Most of the time this is the same as jev-latest", "release_date": "2026-10-14T20:14:00+00:00"},
]}


def real_key():
    """The real TypeSafe key for forwarding to typesafe.ai, or None if only the fake one is set."""
    key = (os.environ.get("TYPESAFE_REAL_API_KEY") or os.environ.get("TYPESAFE_API_KEY") or "").strip()
    return key if key and key != "fake" else None


def make_judges(models, upstream="https://api.typesafe.ai", llama_url=None):
    """{"jev": JevUpstream, <model>: LlamaAnswerer, ...}: every judge shadow mode asks."""
    key = real_key()
    if not key:
        raise SystemExit("shadow mode needs the real key in $TYPESAFE_REAL_API_KEY or $TYPESAFE_API_KEY")
    return {"jev": JevUpstream(upstream, key), **{m: LlamaAnswerer(llama_url, m) for m in models}}


def timed(judge, req, t0=None):
    """Ask one judge and record the result the way the pair logs store it."""
    start = time.time()
    status, body, _, extra = judge.answer(req, start)
    out = {"status": status, "elapsed_s": round(time.time() - start, 3)}
    if t0 is not None:
        out["started_after_s"] = round(start - t0, 3)
    return {**out, "response": body, **extra}


def features(obj, prefix=""):
    """Flatten a JSON value into {path: float}; None and bool get their own features."""
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(features(v, f"{prefix}{k}."))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            out.update(features(v, f"{prefix}{i}."))
    elif obj is None:
        out[prefix + "is_none"] = 1.0
    elif isinstance(obj, bool):
        out[prefix + "bool"] = float(obj)
    elif isinstance(obj, (int, float)):
        out[prefix + "num"] = float(obj)
        out[prefix + "is_none"] = 0.0
    return out


def qsig(questions):
    """Which questions were asked: names, types and option keys (not the wording)."""
    sig = []
    for name, q in sorted(questions.items()):
        crit = q.get("criteria")
        keys = sorted(crit) if isinstance(crit, dict) else len(crit) if isinstance(crit, list) else None
        sig.append((name, q.get("type"), json.dumps(keys)))
    return tuple(sig)


class Tape:
    def __init__(self, paths):
        self.paths = paths
        self.rows = []                          # (source, line_no, qsig, features, response, elapsed_s)
        for path in paths:
            for n, line in enumerate(open(path), 1):
                r = json.loads(line)
                if not (r.get("url", "").endswith("/v1/systemone") and r.get("status") == 200):
                    continue
                req, resp = r.get("request"), r.get("response")
                if not isinstance(req, dict) or not isinstance(resp, dict):
                    continue
                self.rows.append((path, n, qsig(req["questions"]), features(self._observed(req["state"])),
                                  resp, r.get("elapsed_s", 0.0)))
        if not self.rows:
            sys.exit("no 200 /v1/systemone exchanges with JSON bodies in " + ", ".join(paths))
        keys = sorted({k for row in self.rows for k in row[3]})
        self.scale = {}
        for k in keys:
            vals = [row[3].get(k, 0.0) for row in self.rows]
            m = sum(vals) / len(vals)
            sd = math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals))
            self.scale[k] = sd if sd > 1e-9 else 1.0

    @staticmethod
    def _observed(state):
        return state.get("observed", state) if isinstance(state, dict) else {"text": state}

    def nearest(self, request):
        sig, f = qsig(request["questions"]), features(self._observed(request["state"]))
        best, best_d = None, math.inf
        for row in self.rows:
            if row[2] != sig:
                continue
            d = 0.0
            for k, s in self.scale.items():
                d += ((f.get(k, 0.0) - row[3].get(k, 0.0)) / s) ** 2
            d += sum(1.0 for k in f if k not in self.scale)          # fields the tape never saw
            if d < best_d:
                best, best_d = row, d
        return best, (math.sqrt(best_d) if best else None)


class Replayer:
    mode = "replay"

    def __init__(self, paths, delay):
        self.tape, self.delay = Tape(paths), delay

    def describe(self):
        return f"replaying {len(self.tape.rows)} recorded responses from {', '.join(self.tape.paths)}, delay={self.delay}"

    def answer(self, req, t0):
        """(status, body, extra headers, log fields)."""
        row, dist = self.tape.nearest(req)
        if row is None:
            return 422, {"detail": [{"type": "value_error", "loc": ["body", "questions"],
                         "msg": "fake-typesafe: no recorded responses ask this set of questions"}]}, {}, {}
        src, line, _, _, resp, rec_elapsed = row
        wait = rec_elapsed if self.delay == "recorded" else float(self.delay)
        spent = time.time() - t0
        if wait > spent:
            time.sleep(wait - spent)
        return 200, resp, {"x-fake-replay-line": f"{src}:{line}", "x-fake-replay-distance": f"{dist:.3f}"}, \
            {"replay": {"source": src, "line": line, "distance": round(dist, 3)}}


class LlamaAnswerer:
    """Jev-shaped answers from a local llama.cpp model."""
    mode = "llamacpp"

    def __init__(self, url, model):
        self.client = local_judge.LlamaCppClient(url=url)
        self.model = model

    def describe(self):
        return f"answering with llama.cpp model {self.model!r} at {self.client.endpoint}"

    def answer(self, req, t0):
        try:
            dists, tin, tout = self.client.judge(req["state"], req["questions"], model=self.model)
        except ValueError as e:                     # unsupported question type, bad answer token
            return 422, {"detail": [{"type": "value_error", "loc": ["body", "questions"],
                                     "msg": f"fake-typesafe: {e}"}]}, {}, {}
        except Exception as e:                      # llama.cpp unreachable, timeout, HTTP error
            return 502, {"detail": {"error_type": "upstream_error",
                                    "message": f"fake-typesafe: llama.cpp call failed: {type(e).__name__}: {e}"}}, {}, {}
        body = {"model": f"llamacpp/{self.model}", "answers": local_judge.answers(dists, 2),
                "usage": {"input_tokens": tin, "output_tokens": tout}}
        raw = {n: {"type": k, "labels": l, "p": [round(x, 4) for x in p]} for n, (k, l, p) in dists.items()}
        return 200, body, {}, {"llamacpp": {"model": self.model, "distributions": raw}}


class JevUpstream:
    """Forwards a request body to the real TypeSafe API with this server's own key."""
    mode = "jev"

    def __init__(self, base_url, api_key, timeout=30.0):
        import httpx2                               # the SDK's HTTP client; pooled and thread-safe
        self.url = base_url.rstrip("/") + "/v1/systemone"
        self.http = httpx2.Client(timeout=timeout, headers={
            "Accept": "application/json", "Accept-Encoding": "identity",
            "Authorization": f"Bearer {api_key}", "User-Agent": "fake-typesafe-shadow/0.1"})

    def describe(self):
        return f"forwarding to {self.url}"

    def answer(self, req, t0):
        try:
            resp = self.http.post(self.url, json=req)       # one kept-alive connection, no new TLS per call
            try:
                body = resp.json()
            except ValueError:
                body = {"detail": resp.text}
            return resp.status_code, body, {}, {}
        except Exception as e:
            return 502, {"detail": {"error_type": "upstream_error",
                                    "message": f"fake-typesafe: typesafe.ai call failed: {type(e).__name__}: {e}"}}, {}, {}


class ShadowAnswerer:
    """Send every request to every judge (real Jev and one or more llama.cpp models). The
    primary's answer goes back to the client as soon as it arrives; the others (shadows)
    only get logged. When all are done, one record holding every answer is appended to
    the pair log: {"i", "t", "primary", "request", "answers": {judge: result}}."""
    mode = "shadow"

    def __init__(self, judges, primary, pair_log, live=None):
        if primary not in judges:
            raise SystemExit(f"--primary {primary!r} is not one of {list(judges)}")
        # Shadows asked during the flight: by default all of them. Leave local models out
        # (--live jev) when they share a GPU with a local primary, and answer them after the
        # flight instead (compare_judges.py does), so they can't slow the primary down.
        live = set(judges) if live is None else set(live)
        self.judges = {n: j for n, j in judges.items() if n == primary or n in live}
        self.deferred = [n for n in judges if n not in self.judges]
        self.primary, self.pair_log = primary, pair_log
        self.pool = ThreadPoolExecutor(max_workers=16)
        self.lock, self.counter = threading.Lock(), itertools.count(1)

    def describe(self):
        judges = "; ".join(f"{n}: {j.describe()}" for n, j in self.judges.items())
        later = f"; answered after the flight: {self.deferred}" if self.deferred else ""
        return f"shadow mode, primary={self.primary}; {judges}{later}; pairs -> {self.pair_log}"

    def answer(self, req, t0):
        n = next(self.counter)
        futs = {name: self.pool.submit(timed, j, req, t0) for name, j in self.judges.items()}
        record = {"i": n, "t": round(t0, 3), "primary": self.primary, "request": req, "answers": {}}
        remaining = [len(futs)]

        def done(_):                                # write the pair record once the last judge lands
            with self.lock:
                remaining[0] -= 1
                if remaining[0]:
                    return
                for name, f in futs.items():
                    try:
                        record["answers"][name] = f.result()
                    except Exception as e:
                        record["answers"][name] = {"status": 599, "error": f"{type(e).__name__}: {e}"}
                if self.pair_log:
                    with open(self.pair_log, "a") as fh:
                        fh.write(json.dumps(record) + "\n")

        for f in futs.values():
            f.add_done_callback(done)
        try:
            res = futs[self.primary].result()
        except Exception as e:
            return 502, {"detail": {"error_type": "upstream_error", "message": f"fake-typesafe: {e}"}}, {}, {}
        return res["status"], res["response"], {"x-fake-primary": self.primary, "x-fake-pair": str(n)}, \
            {"shadow": {"pair": n, "primary": self.primary}}


def make_handler(answerer, log_path):
    lock, counter = threading.Lock(), itertools.count(1)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "fake-typesafe/0.1"

        def log_message(self, fmt, *args):
            pass

        def _send(self, status, body, extra=None):
            data = json.dumps(body).encode()
            headers = {"content-type": "application/json", "content-length": str(len(data)),
                       "x-typesafe-request-id": f"req_fake_{next(counter):06d}", **(extra or {})}
            self.send_response(status)
            for k, v in headers.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)
            return headers

        def _log(self, t0, status, req_body, resp_headers, resp_body, extra=None):
            if not log_path:
                return
            rec = typesafe_wirelog.record(t0, self.command, f"http://{self.headers.get('host', '')}{self.path}",
                                          status, self.headers, req_body, resp_headers, resp_body)
            rec.update(extra or {})
            with lock, open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")

        def _authorized(self):
            auth = self.headers.get("authorization", "")
            return auth.lower().startswith("bearer ") and auth[7:].strip()

        def do_GET(self):
            t0 = time.time()
            if self.path.rstrip("/") == "/v1/models":
                if not self._authorized():
                    return self._deny(t0, None)
                h = self._send(200, MODELS)
                return self._log(t0, 200, None, h, MODELS)
            body = {"detail": "Not Found"}
            self._log(t0, 404, None, self._send(404, body), body)

        def _deny(self, t0, req_body):
            body = {"detail": {"error_type": "authentication_error",
                               "message": "Must supply an API key! Check your request and try again."}}
            self._log(t0, 403, req_body, self._send(403, body), body)

        def _invalid(self, t0, req_body, loc, msg, kind="missing"):
            body = {"detail": [{"type": kind, "loc": ["body", *loc], "msg": msg}]}
            self._log(t0, 422, req_body, self._send(422, body), body)

        def do_POST(self):
            t0 = time.time()
            raw = self.rfile.read(int(self.headers.get("content-length", 0) or 0))
            enc = self.headers.get("content-encoding", "").lower()
            try:
                if enc == "zstd":
                    raw = zstd.decompress(raw)
                elif enc == "gzip":
                    raw = gzip.decompress(raw)
                req = json.loads(raw) if raw else None
            except Exception as e:
                return self._invalid(t0, None, [], f"could not decode body ({enc or 'identity'}): {e}", "json_invalid")
            if self.path.rstrip("/") != "/v1/systemone":
                body = {"detail": "Not Found"}
                return self._log(t0, 404, req, self._send(404, body), body)
            if not self._authorized():
                return self._deny(t0, req)
            if not isinstance(req, dict):
                return self._invalid(t0, req, [], "Input should be a valid dictionary", "dict_type")
            for field in ("state", "questions"):
                if field not in req:
                    return self._invalid(t0, req, [field], "Field required")
            if not isinstance(req["questions"], dict) or not req["questions"]:
                return self._invalid(t0, req, ["questions"],
                                     "Dictionary should have at least 1 item after validation, not 0", "too_short")
            status, resp, extra_headers, log_extra = answerer.answer(req, t0)
            h = self._send(status, resp, {"x-fake-mode": answerer.mode, **extra_headers})
            self._log(t0, status, req, h, resp, log_extra)

    return Handler


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--mode", choices=["replay", "llamacpp", "shadow"], default="replay")
    p.add_argument("--primary", default="jev",
                   help="shadow mode: whose answers go back to the client, 'jev' or a --llama-model name "
                        "(the others are only logged)")
    p.add_argument("--pair-log", default="typesafe_wire_shadow_pairs.jsonl",
                   help="shadow mode: JSON lines, one record per request with both judges' responses")
    p.add_argument("--live", nargs="+", default=None,
                   help="shadow mode: judges to ask during the flight besides the primary (default: all)")
    p.add_argument("--upstream", default="https://api.typesafe.ai",
                   help="shadow mode: real TypeSafe API root; key from $TYPESAFE_REAL_API_KEY or $TYPESAFE_API_KEY")
    p.add_argument("--tape", nargs="+", default=["typesafe_wire_seed1.jsonl"],
                   help="wire logs (typesafe_wirelog.py JSON lines) to replay from")
    p.add_argument("--llama-url", default=None, help="llamacpp mode: server URL (default $LLAMACPP_URL)")
    p.add_argument("--llama-model", nargs="+", default=None,
                   help="model name(s) as llama.cpp lists them (default $LLAMACPP_MODEL). llamacpp mode uses "
                        "the first; shadow mode asks every one")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8099)
    p.add_argument("--log", default="typesafe_wire_fake.jsonl", help="JSON-lines log of every exchange ('' to disable)")
    p.add_argument("--delay", default="recorded",
                   help="replay mode: response delay, 'recorded' (the matched call's real latency) or seconds, e.g. 0")
    a = p.parse_args()
    if a.mode == "replay":
        answerer = Replayer(a.tape, a.delay)
    else:
        models = a.llama_model or ([os.environ["LLAMACPP_MODEL"]] if os.environ.get("LLAMACPP_MODEL") else [])
        if not models:
            sys.exit(f"{a.mode} mode needs --llama-model or LLAMACPP_MODEL")
        if a.mode == "llamacpp":
            answerer = LlamaAnswerer(a.llama_url, models[0])
        else:
            answerer = ShadowAnswerer(make_judges(models, a.upstream, a.llama_url), a.primary,
                                      a.pair_log or None, a.live)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(answerer, a.log or None))
    print(f"fake-typesafe: {answerer.describe()} on http://{a.host}:{a.port} (log={a.log or 'off'})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass

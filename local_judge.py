"""Drop-in stand-in for TypeSafeClient.system_one, backed by a local llama.cpp server.

Jev is a hosted model; this lets the same Choice / Score / Noul questions be
answered by any GGUF model behind llama.cpp's OpenAI-compatible API (llama-server
or llama-swap), so a flight costs nothing and can run fully offline.

Each question becomes one request whose answer is exactly ONE token, constrained
by a grammar: a letter for a Choice option, a digit for a Score level, Y/N for a
Noul. The distribution over those tokens (from logprobs) gives the same
probability-shaped answers Jev returns:

  Choice -> .choice (argmax), .confidence (top probability), .probabilities
  Score  -> .score = expected level index (0 .. n-1), e.g. risk in [0, 2],
            .confidence (top probability), .legend, .probabilities keyed "0".."n-1"
  Noul   -> .noul  = P(true)

`answers()` builds these as Jev's wire-format dicts; `system_one()` and
fake_typesafe.py both use it, so the in-process backend and the fake server can't drift.

The questions are asked in parallel. Each prompt puts the fixed question text
before the changing state, so llama.cpp's prompt cache can reuse that prefix.

Configure with environment variables:
  JEV_BACKEND=llamacpp          switch tactics.py / tunnel_tactics.py over to this
  LLAMACPP_URL                  base URL, e.g. http://127.0.1.11:8080 (with /v1 or without)
  LLAMACPP_API_KEY              bearer token, if the server wants one (LLAMA_API_KEY also accepted)
  LLAMACPP_MODEL                model name as the server lists it (llama-swap needs it)
  LLAMACPP_TIMEOUT              seconds per request, default 10
"""
import http.client, json, math, os, string, threading, urllib.parse
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

SYSTEM = ("You make fast, single-token judgments for a control system. Read the JSON "
          "state and the question, then answer with exactly one of the allowed tokens "
          "and nothing else.")


def enabled():
    return os.environ.get("JEV_BACKEND", "").lower() == "llamacpp"


def make_client(default_model):
    """(client, model, backend) for the tacticians: a LlamaCppClient when
    JEV_BACKEND=llamacpp, otherwise the real TypeSafeClient (with wire logging if
    TYPESAFE_WIRELOG is set). Imports the SDK lazily so this module stays stdlib-only."""
    if enabled():
        return LlamaCppClient(), os.environ.get("LLAMACPP_MODEL", default_model), "llamacpp"
    from typesafe_sdk import TypeSafeClient
    import typesafe_wirelog
    key = os.environ.get("TYPESAFE_API_KEY") or os.environ.get("JEV_API_KEY")
    if not key:
        raise RuntimeError("set TYPESAFE_API_KEY, or JEV_BACKEND=llamacpp (see .env.example)")
    return TypeSafeClient(api_key=key, **typesafe_wirelog.client_kwargs()), default_model, "typesafe"


def answers(dists, ndigits=None):
    """Jev wire-format answers from judge()'s distributions, optionally rounded."""
    r = (lambda x: round(x, ndigits)) if ndigits is not None else (lambda x: x)
    out = {}
    for name, (kind, labels, p) in dists.items():
        top = max(range(len(p)), key=p.__getitem__)
        if kind == "choice":
            out[name] = {"type": "choice", "choice": labels[top], "confidence": r(p[top]),
                         "probabilities": {k: r(v) for k, v in zip(labels, p)}}
        elif kind == "score":
            out[name] = {"type": "score", "score": r(sum(i * v for i, v in enumerate(p))),
                         "confidence": r(p[top]),
                         "legend": {str(i): c for i, c in enumerate(labels)},
                         "probabilities": {str(i): r(v) for i, v in enumerate(p)}}
        else:
            out[name] = {"type": "noul", "noul": r(p[0])}
    return out


def _fmt(content):
    return content if isinstance(content, str) else json.dumps(content, indent=1)


def _dump(q):
    """An SDK question object, or the same question already as a JSON dict (wire format)."""
    return q if isinstance(q, dict) else q.model_dump()


def _spec(d):
    """(prompt text, allowed tokens, kind, labels) for one question in wire format."""
    kind, instr, crit = d["type"], _fmt(d.get("instructions")), d.get("criteria")
    if kind == "choice":
        labels = list(crit)
        toks = list(string.ascii_uppercase[:len(labels)])
        opts = "\n".join(f"{t}: {k} - {crit[k]}" for t, k in zip(toks, labels))
    elif kind == "score":
        labels = list(crit)
        if len(labels) > 10:
            raise ValueError("Score questions with more than 10 levels need multi-token answers")
        toks = [str(i) for i in range(len(labels))]
        opts = "\n".join(f"{t}: {c}" for t, c in zip(toks, labels))
    elif kind == "noul":
        labels, toks = ["true", "false"], ["Y", "N"]
        crit = crit or {}
        opts = (f"Y: yes, true. {crit.get('true', '')}\n"
                f"N: no, false. {crit.get('false', '')}")
    else:
        raise ValueError(f"unsupported question type {kind!r}")
    text = f"{instr}\n\nOptions:\n{opts}"
    tail = f"Answer with exactly one of: {', '.join(toks)}"
    return (text, tail), toks, kind, labels


class LlamaCppClient:
    def __init__(self, url=None, api_key=None, timeout=None):
        url = (url or os.environ.get("LLAMACPP_URL") or "").rstrip("/")
        if not url:
            raise RuntimeError("set LLAMACPP_URL (e.g. http://127.0.1.11:8080)")
        self.endpoint = url + ("" if url.endswith("/v1") else "/v1") + "/chat/completions"
        u = urllib.parse.urlsplit(self.endpoint)
        self._conn_args = (http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection,
                           u.hostname, u.port)
        self._path = u.path
        self._tls = threading.local()                # one keep-alive connection per pool thread
        self.api_key = api_key if api_key is not None else os.environ.get("LLAMACPP_API_KEY") or os.environ.get("LLAMA_API_KEY")
        self.timeout = float(timeout or os.environ.get("LLAMACPP_TIMEOUT", 10))
        self._pool = ThreadPoolExecutor(max_workers=8)
        self._specs = {}

    def _post(self, body):
        data = json.dumps(body).encode()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        for attempt in (0, 1):                       # retry once if a kept-alive connection went stale
            conn = getattr(self._tls, "conn", None)
            fresh = conn is None
            if fresh:
                cls, host, port = self._conn_args
                conn = self._tls.conn = cls(host, port, timeout=self.timeout)
            try:
                conn.request("POST", self._path, data, headers)
                resp = conn.getresponse()
                raw = resp.read()
            except (http.client.HTTPException, OSError):
                conn.close()
                self._tls.conn = None
                if fresh or attempt:
                    raise
                continue
            if resp.status != 200:
                raise RuntimeError(f"llama.cpp HTTP {resp.status}: {raw[:300].decode('utf-8', 'replace')}")
            return json.loads(raw)

    def _ask(self, model, state_json, spec):
        (text, tail), toks, kind, labels = spec
        body = {
            "model": model,
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": f"QUESTION:\n{text}\n\nSTATE:\n{state_json}\n\n{tail}"}],
            "max_tokens": 1,
            "temperature": 0.0,
            "logprobs": True,
            "top_logprobs": 20,
            "grammar": "root ::= " + " | ".join(f'"{t}"' for t in toks),
            "chat_template_kwargs": {"enable_thinking": False},
            "cache_prompt": True,
        }
        r = self._post(body)
        ch = r["choices"][0]
        picked = (ch.get("message", {}).get("content") or "").strip()
        probs = dict.fromkeys(toks, 0.0)
        try:
            for alt in ch["logprobs"]["content"][0]["top_logprobs"]:
                t = alt["token"].strip()
                if t in probs:
                    probs[t] += math.exp(alt["logprob"])
        except (KeyError, IndexError, TypeError):
            pass
        z = sum(probs.values())
        if z <= 0:                                   # no logprobs: trust the sampled token
            if picked not in probs:
                raise ValueError(f"model answered {picked!r}, expected one of {toks}")
            probs[picked], z = 1.0, 1.0
        p = [probs[t] / z for t in toks]
        u = r.get("usage", {})
        return kind, labels, p, u.get("prompt_tokens", 0), u.get("completion_tokens", 0)

    def judge(self, state, questions, *, model):
        """Raw distributions: ({name: (kind, labels, probabilities)}, input_tokens, output_tokens).
        `questions` may be SDK objects or wire-format dicts."""
        state_json = json.dumps(state, indent=1, default=str)
        specs = {}
        for name, q in questions.items():
            d = _dump(q)
            key = json.dumps(d, sort_keys=True, default=str)
            if key not in self._specs:
                self._specs[key] = _spec(d)
            specs[name] = self._specs[key]
        futs = {n: self._pool.submit(self._ask, model, state_json, s) for n, s in specs.items()}
        out, tin, tout = {}, 0, 0
        for name, f in futs.items():
            kind, labels, p, pi, po = f.result()
            out[name] = (kind, labels, p)
            tin, tout = tin + pi, tout + po
        return out, tin, tout

    def system_one(self, state, questions, *, model):
        dists, tin, tout = self.judge(state, questions, model=model)
        return SimpleNamespace(answers={n: SimpleNamespace(**a) for n, a in answers(dists).items()},
                               usage=SimpleNamespace(input_tokens=tin, output_tokens=tout))

    def close(self):
        self._pool.shutdown(wait=False, cancel_futures=True)

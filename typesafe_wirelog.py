"""Log every HTTP exchange with the TypeSafe API as JSON lines, to study the wire format.

Enabled by setting TYPESAFE_WIRELOG=<path.jsonl>. tactics.py and tunnel_tactics.py
then build their TypeSafeClient with this transport and with compression off, so
request bodies are plain JSON instead of zstd. Each line is one exchange:

  {"t": <unix time>, "elapsed_s", "method", "url", "status",
   "request_headers", "request": <body>, "response_headers", "response": <body>}

Bodies are parsed as JSON when they are JSON, otherwise kept as text. The
Authorization header is redacted; nothing else is.
"""
import json, os, threading, time
import httpx2

REDACT = {"authorization", "cookie", "set-cookie"}


def path():
    return os.environ.get("TYPESAFE_WIRELOG") or None


def _body(raw, headers):
    if not raw:
        return None
    text = raw.decode("utf-8", "replace")
    if "json" in headers.get("content-type", "") or text[:1] in "{[":
        try:
            return json.loads(text)
        except ValueError:
            pass
    return text


def redact(headers):
    return {k.lower(): ("<redacted>" if k.lower() in REDACT else v) for k, v in headers.items()}


def record(t0, method, url, status, req_headers, req, resp_headers, resp):
    """One wire-log line. fake_typesafe.py writes the same records and replays them."""
    return {"t": round(t0, 3), "elapsed_s": round(time.time() - t0, 3), "method": method, "url": url,
            "status": status, "request_headers": redact(req_headers), "request": req,
            "response_headers": redact(resp_headers), "response": resp}


class WireLogTransport(httpx2.BaseTransport):
    def __init__(self, out_path, inner=None):
        self.inner = inner or httpx2.HTTPTransport()
        self.out_path = out_path
        self._lock = threading.Lock()

    def handle_request(self, request):
        req_raw = request.read()
        t0 = time.time()
        response = self.inner.handle_request(request)
        resp_raw = response.read()                 # decoded body; stays cached for the SDK
        rec = record(t0, request.method, str(request.url), response.status_code,
                     request.headers, _body(req_raw, request.headers),
                     response.headers, _body(resp_raw, response.headers))
        with self._lock, open(self.out_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        return response

    def close(self):
        self.inner.close()


def client_kwargs():
    """Extra TypeSafeClient kwargs: the logging transport, and no compression."""
    p = path()
    return {"transport": WireLogTransport(p), "compression": False} if p else {}

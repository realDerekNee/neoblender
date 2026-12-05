"""Model backends: anthropic / openai / google over stdlib HTTP, plus an offline `replay` backend.

Model spec strings: "<provider>:<model_id>", e.g. "anthropic:claude-opus-5-5", "openai:gpt-5.2",
"google:gemini-3-pro", "replay:ref". A bare model id is mapped by prefix (claude-* -> anthropic,
gpt-*/o<digit>* -> openai, gemini-* -> google).

Keys (env): ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY (or GOOGLE_API_KEY).

"claudecode:<model_id>" runs the model through the local Claude Code CLI (`claude -p`) on whatever subscription
that CLI is logged in with: no API key, nothing billed per token. It is made to behave like the plain API call:
the eval's own system prompt replaces Claude Code's, no tools, no MCP servers, no user/project settings, an empty
working directory (no CLAUDE.md), one model turn; the repair turn resumes the same session. Usage comes from the
CLI's JSON; cost_usd is the API-equivalent price of those tokens (no caching), not money spent.
Optional base URLs: ANTHROPIC_BASE_URL, OPENAI_BASE_URL, GEMINI_BASE_URL.

Every call returns dict(text, usage{input_tokens, output_tokens, reasoning_tokens, cached_input_tokens},
usage_source "api"|"tiktoken", latency_ms, stop_reason, request_id). No sampling parameters are sent
(temperature etc.), so each provider's default sampling is used; reasoning effort is passed through
only when --effort is given.
"""

import json
import os
import re
import time
import urllib.error
import urllib.request

from . import execute, prompts

REPLAY_DIR = os.path.join(execute.EVAL_DIR, "replay")


class ApiError(Exception):
    def __init__(self, msg, status=None, retryable=False):
        super().__init__(msg)
        self.status = status
        self.retryable = retryable


def parse_spec(spec):
    if ":" in spec:
        prov, model = spec.split(":", 1)
        return prov.strip().lower(), model.strip()
    m = spec.strip()
    if m.startswith("claude"):
        return "anthropic", m
    if m.startswith("gpt") or re.match(r"o\d", m):
        return "openai", m
    if m.startswith("gemini"):
        return "google", m
    raise ValueError(f"cannot infer provider for model '{spec}' (use provider:model)")


def _post(url, headers, body, timeout):
    data = json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"content-type": "application/json", **headers}, method="POST")
    t = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            payload = json.loads(r.read().decode())
            rid = r.headers.get("request-id") or r.headers.get("x-request-id")
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")[:800]
        raise ApiError(f"HTTP {e.code}: {detail}", status=e.code, retryable=e.code in (408, 409, 429, 500, 502, 503, 504, 529))
    except (urllib.error.URLError, TimeoutError) as e:
        raise ApiError(f"network error: {e}", retryable=True)
    return payload, (time.perf_counter() - t) * 1000.0, rid


def _key(*names):
    for n in names:
        v = os.environ.get(n)
        if v:
            return v
    raise ApiError(f"missing API key: set {' or '.join(names)}")


def _sse_events(resp):
    """Yield parsed JSON `data:` payloads from a server-sent-events HTTP response."""
    buf = []
    for raw in resp:
        line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
        if not line:
            if buf:
                data = "\n".join(buf)
                buf = []
                if data.strip() and data.strip() != "[DONE]":
                    yield json.loads(data)
            continue
        if line.startswith("data:"):
            buf.append(line[5:].lstrip())
    if buf and "\n".join(buf).strip():
        yield json.loads("\n".join(buf))


def call_anthropic(model, system, messages, max_tokens, effort=None, timeout=600):
    """Messages API with streaming (long thinking + large max_tokens can exceed non-streaming limits).
    No `thinking` field is sent: Claude 5.x models run adaptive thinking by default. No sampling params
    (temperature/top_p/top_k are rejected on current models)."""
    base = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com").rstrip("/")
    body = {"model": model, "max_tokens": max_tokens, "system": system, "messages": messages, "stream": True}
    if effort:
        body["output_config"] = {"effort": effort}
    headers = {"content-type": "application/json", "x-api-key": _key("ANTHROPIC_API_KEY"),
               "anthropic-version": "2026-10-21"}
    req = urllib.request.Request(base + "/v1/messages", data=json.dumps(body).encode(), headers=headers, method="POST")
    t = time.perf_counter()
    text, u_in, u_out, stop, mid = [], {}, 0, None, None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            rid = r.headers.get("request-id")
            for ev in _sse_events(r):
                typ = ev.get("type")
                if typ == "message_start":
                    msg = ev.get("message", {})
                    mid = msg.get("id")
                    u_in = msg.get("usage", {}) or {}
                    u_out = u_in.get("output_tokens", 0) or 0
                elif typ == "content_block_delta" and ev.get("delta", {}).get("type") == "text_delta":
                    text.append(ev["delta"].get("text", ""))
                elif typ == "message_delta":
                    stop = (ev.get("delta") or {}).get("stop_reason") or stop
                    u = ev.get("usage") or {}
                    u_out = u.get("output_tokens", u_out)
                    for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
                        if u.get(k) is not None:
                            u_in[k] = u[k]
                elif typ == "error":
                    err = ev.get("error", {})
                    et = err.get("type", "")
                    raise ApiError(f"stream error {et}: {err.get('message')}",
                                   retryable=et in ("overloaded_error", "api_error", "rate_limit_error"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")[:800]
        raise ApiError(f"HTTP {e.code}: {detail}", status=e.code, retryable=e.code in (408, 409, 429, 500, 502, 503, 504, 529))
    except (urllib.error.URLError, TimeoutError) as e:
        raise ApiError(f"network error: {e}", retryable=True)
    ms = (time.perf_counter() - t) * 1000.0
    cread = u_in.get("cache_read_input_tokens", 0) or 0
    usage = {"input_tokens": (u_in.get("input_tokens", 0) or 0) + cread + (u_in.get("cache_creation_input_tokens", 0) or 0),
             "output_tokens": u_out,  # includes thinking tokens
             "reasoning_tokens": None,
             "cached_input_tokens": cread}
    return {"text": "".join(text), "usage": usage, "usage_source": "api", "latency_ms": ms,
            "stop_reason": stop, "request_id": rid or mid}


def call_openai(model, system, messages, max_tokens, effort=None, timeout=600):
    base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    msgs = [{"role": "system", "content": system}] + messages
    body = {"model": model, "messages": msgs, "max_completion_tokens": max_tokens}
    if effort:
        body["reasoning_effort"] = effort
    payload, ms, rid = _post(base + "/chat/completions", {"authorization": "Bearer " + _key("OPENAI_API_KEY")}, body, timeout)
    ch = (payload.get("choices") or [{}])[0]
    text = (ch.get("message") or {}).get("content") or ""
    u = payload.get("usage", {})
    det = u.get("completion_tokens_details") or {}
    pdet = u.get("prompt_tokens_details") or {}
    usage = {"input_tokens": u.get("prompt_tokens", 0), "output_tokens": u.get("completion_tokens", 0),  # incl. reasoning
             "reasoning_tokens": det.get("reasoning_tokens"), "cached_input_tokens": pdet.get("cached_tokens", 0)}
    return {"text": text, "usage": usage, "usage_source": "api", "latency_ms": ms,
            "stop_reason": ch.get("finish_reason"), "request_id": rid or payload.get("id")}


def call_google(model, system, messages, max_tokens, effort=None, timeout=600):
    base = os.environ.get("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
    contents = [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]} for m in messages]
    body = {"systemInstruction": {"parts": [{"text": system}]}, "contents": contents,
            "generationConfig": {"maxOutputTokens": max_tokens}}
    if effort:
        body["generationConfig"]["thinkingConfig"] = {"thinkingLevel": effort}
    payload, ms, rid = _post(f"{base}/models/{model}:generateContent",
                             {"x-goog-api-key": _key("GEMINI_API_KEY", "GOOGLE_API_KEY")}, body, timeout)
    cand = (payload.get("candidates") or [{}])[0]
    parts = (cand.get("content") or {}).get("parts", [])
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    u = payload.get("usageMetadata", {})
    thoughts = u.get("thoughtsTokenCount", 0) or 0
    usage = {"input_tokens": u.get("promptTokenCount", 0),
             "output_tokens": (u.get("candidatesTokenCount", 0) or 0) + thoughts,  # thinking is billed as output
             "reasoning_tokens": thoughts, "cached_input_tokens": u.get("cachedContentTokenCount", 0) or 0}
    return {"text": text, "usage": usage, "usage_source": "api", "latency_ms": ms,
            "stop_reason": cand.get("finishReason"), "request_id": rid or payload.get("responseId")}


def replay_root(set_name):
    """A replay set is a name under bench/eval/replay/ or a directory path (e.g. results/<run>/responses/<model>)."""
    if os.path.isabs(set_name):
        return set_name
    if os.sep in set_name:
        for base in (os.getcwd(), execute.EVAL_DIR, execute.ROOT):
            if os.path.isdir(os.path.join(base, set_name)):
                return os.path.abspath(os.path.join(base, set_name))
        return os.path.abspath(set_name)
    return os.path.join(REPLAY_DIR, set_name)


def replay_path(set_name, task_id, track, sample, turn):
    suffix = ".repair.md" if turn > 0 else ".md"
    return os.path.join(replay_root(set_name), task_id, track, f"s{sample}{suffix}")


def replay_available(set_name, task_id, track, sample):
    return os.path.exists(replay_path(set_name, task_id, track, sample, 0))


def call_replay(set_name, system, messages, task_id, track, sample, turn):
    p = replay_path(set_name, task_id, track, sample, turn)
    if not os.path.exists(p):
        raise ApiError(f"no replay response at {os.path.relpath(p, execute.EVAL_DIR)}")
    text = open(p).read()
    # tiktoken estimate: message texts + a small per-message framing overhead
    n_in = prompts.count_tokens(system) + sum(prompts.count_tokens(m["content"]) + 4 for m in messages) + 4
    usage = {"input_tokens": n_in, "output_tokens": prompts.count_tokens(text), "reasoning_tokens": 0, "cached_input_tokens": 0}
    return {"text": text, "usage": usage, "usage_source": "tiktoken", "latency_ms": 0.0, "stop_reason": "replay",
            "request_id": os.path.relpath(p, execute.EVAL_DIR)}


_CC_SESSIONS = {}  # (first user message, first reply) -> Claude Code session id, for the repair turn
_CC_CWD = os.path.join(os.environ.get("TMPDIR", "/tmp"), "hb_eval_claudecode")


def call_claudecode(model, system, messages, max_tokens, effort=None, timeout=900):
    """One model turn through `claude -p` (see module docstring)."""
    import subprocess

    os.makedirs(_CC_CWD, exist_ok=True)
    cmd = ["claude", "-p", "--model", model, "--system-prompt", system, "--tools", "", "--strict-mcp-config",
           "--setting-sources", "", "--output-format", "json"]
    if effort:
        cmd += ["--effort", effort]
    prompt = messages[-1]["content"]
    if len(messages) > 1:
        sid = _CC_SESSIONS.get((messages[0]["content"], messages[1]["content"]))
        if sid is None:
            raise ApiError("claudecode: no session to resume for the repair turn")
        cmd += ["--resume", sid]
    env = dict(os.environ, CLAUDE_CODE_MAX_OUTPUT_TOKENS=str(max_tokens))
    t = time.perf_counter()
    try:
        p = subprocess.run(cmd, input=prompt, capture_output=True, text=True, cwd=_CC_CWD, env=env, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise ApiError(f"claudecode: timed out after {timeout} s", retryable=True)
    ms = (time.perf_counter() - t) * 1000.0
    try:
        d = json.loads(p.stdout)
    except json.JSONDecodeError:
        raise ApiError(f"claudecode: exit {p.returncode}: {(p.stdout + p.stderr)[-600:]}", retryable=True)
    if d.get("is_error") or d.get("subtype") not in (None, "success"):
        msg = str(d.get("result") or d.get("subtype"))[:600]
        raise ApiError(f"claudecode: {msg}", retryable=any(k in msg.lower() for k in ("overloaded", "rate", "limit", "timeout")))
    u = d.get("usage") or {}
    cread = u.get("cache_read_input_tokens", 0) or 0
    cwrite = u.get("cache_creation_input_tokens", 0) or 0
    usage = {"input_tokens": (u.get("input_tokens", 0) or 0) + cread + cwrite,
             "output_tokens": u.get("output_tokens", 0) or 0,  # includes thinking tokens
             "reasoning_tokens": None,
             "cached_input_tokens": 0,  # priced like the uncached API calls of the other backends
             "cc_cache_read_tokens": cread}
    text = d.get("result") or ""
    if len(messages) == 1 and d.get("session_id"):
        _CC_SESSIONS[(messages[0]["content"], text)] = d["session_id"]
    return {"text": text, "usage": usage, "usage_source": "claude-code", "latency_ms": ms,
            "stop_reason": d.get("stop_reason") or d.get("subtype"), "request_id": d.get("session_id")}


CALLERS = {"anthropic": call_anthropic, "openai": call_openai, "google": call_google, "claudecode": call_claudecode}


def call(spec, system, messages, max_tokens, effort=None, ctx=None, http_retries=0):
    prov, model = parse_spec(spec)
    if prov == "replay":
        return call_replay(model, system, messages, ctx["task"], ctx["track"], ctx["sample"], ctx["turn"])
    fn = CALLERS[prov]
    attempt = 0
    while True:
        try:
            return fn(model, system, messages, max_tokens, effort)
        except ApiError as e:
            if attempt >= http_retries or not e.retryable:
                raise
            attempt += 1
            time.sleep(min(60, 5 * 2 ** (attempt - 1)))


def price_for(spec, prices):
    prov, model = parse_spec(spec)
    if prov == "replay":
        return None
    return prices.get("models", {}).get(model)


def cost_usd(usage, price):
    if not price:
        return 0.0
    cached = usage.get("cached_input_tokens") or 0
    fresh_in = max(0, usage["input_tokens"] - cached)
    c = fresh_in * price["input_per_mtok"] / 1e6 + usage["output_tokens"] * price["output_per_mtok"] / 1e6
    if cached:
        c += cached * price.get("cached_input_per_mtok", price["input_per_mtok"]) / 1e6
    return c

#!/usr/bin/env python3
"""Offline tests: provider HTTP adapters against a local mock server (127.0.0.1, fake keys), the spend
guard, code extraction, error sanitizing, and one end-to-end paid-path run that never leaves localhost.

    /Users/.../.venv-bpy/bin/python bench/eval/tests/test_offline.py
"""

import http.server
import json
import os
import shutil
import sys
import threading
import unittest

EVAL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, EVAL)
from lib import backends, prompts, score  # noqa: E402
import run_eval  # noqa: E402

SEEN = []


def _reply_for(system):
    """Reference solution of hs04 in the requested track (system prompt tells which)."""
    t = score.load_task("hs04_vase_revolve")
    if "HyperBlend" in system:
        return "```hb\n" + score.ref_source(t, "hb") + "```\n"
    return "```python\n" + score.ref_source(t, "bpy") + "```\n"


class Mock(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])).decode())
        SEEN.append({"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()}, "body": body})
        if self.path == "/v1/messages":
            text = _reply_for(body["system"])
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.send_header("request-id", "req_mock")
            self.end_headers()
            evs = [{"type": "message_start", "message": {"id": "msg_mock", "usage": {"input_tokens": 1234, "output_tokens": 1}}},
                   {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
                   {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
                   {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": text[:20]}},
                   {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": text[20:]}},
                   {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 2000}},
                   {"type": "message_stop"}]
            for e in evs:
                self.wfile.write(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode())
            return
        if self.path == "/v1/chat/completions":
            text = _reply_for(body["messages"][0]["content"])
            out = {"id": "chatcmpl-mock", "choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                   "usage": {"prompt_tokens": 900, "completion_tokens": 3000, "completion_tokens_details": {"reasoning_tokens": 2500},
                             "prompt_tokens_details": {"cached_tokens": 0}}}
        elif ":generateContent" in self.path:
            text = _reply_for(body["systemInstruction"]["parts"][0]["text"])
            out = {"candidates": [{"content": {"parts": [{"text": "thinking...", "thought": True}, {"text": text}]}, "finishReason": "STOP"}],
                   "usageMetadata": {"promptTokenCount": 1000, "candidatesTokenCount": 400, "thoughtsTokenCount": 1600}, "responseId": "g-mock"}
        else:
            self.send_response(404)
            self.end_headers()
            return
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class OfflineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Mock)
        cls.th = threading.Thread(target=cls.srv.serve_forever, daemon=True)
        cls.th.start()
        base = f"http://127.0.0.1:{cls.srv.server_address[1]}"
        cls.saved = {k: os.environ.get(k) for k in ("ANTHROPIC_BASE_URL", "OPENAI_BASE_URL", "GEMINI_BASE_URL",
                                                    "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY")}
        os.environ.update({"ANTHROPIC_BASE_URL": base, "OPENAI_BASE_URL": base + "/v1", "GEMINI_BASE_URL": base + "/v1beta",
                           "ANTHROPIC_API_KEY": "test-key-a", "OPENAI_API_KEY": "test-key-o", "GEMINI_API_KEY": "test-key-g"})

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()
        for k, v in cls.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def _call(self, spec, track="hb"):
        t = score.load_task("hs04_vase_revolve")
        SEEN.clear()
        r = backends.call(spec, prompts.system_prompt(track), [{"role": "user", "content": prompts.user_prompt(t, track)}], 16000)
        return r, SEEN[-1]

    def test_anthropic(self):
        r, req = self._call("anthropic:claude-opus-5-5")
        self.assertEqual(req["path"], "/v1/messages")
        self.assertEqual(req["headers"]["x-api-key"], "test-key-a")
        self.assertEqual(req["headers"]["anthropic-version"], "2026-10-21")
        b = req["body"]
        self.assertTrue(b["stream"])
        for banned in ("temperature", "top_p", "top_k", "thinking"):
            self.assertNotIn(banned, b)
        self.assertEqual(r["usage"]["input_tokens"], 1234)
        self.assertEqual(r["usage"]["output_tokens"], 2000)
        self.assertTrue(r["text"].startswith("```hb"))
        self.assertEqual(r["stop_reason"], "end_turn")

    def test_openai(self):
        r, req = self._call("openai:gpt-6.2-astra", "bpy")
        self.assertEqual(req["path"], "/v1/chat/completions")
        self.assertEqual(req["headers"]["authorization"], "Bearer test-key-o")
        self.assertEqual(req["body"]["messages"][0]["role"], "system")
        self.assertEqual(req["body"]["max_completion_tokens"], 16000)
        self.assertEqual((r["usage"]["input_tokens"], r["usage"]["output_tokens"], r["usage"]["reasoning_tokens"]), (900, 3000, 2500))
        self.assertTrue(r["text"].startswith("```python"))

    def test_google(self):
        r, req = self._call("google:gemini-4-carbon")
        self.assertIn("/v1beta/models/gemini-4-carbon:generateContent", req["path"])
        self.assertEqual(req["headers"]["x-goog-api-key"], "test-key-g")
        self.assertEqual(r["usage"]["output_tokens"], 2000)  # candidates + thoughts
        self.assertNotIn("thinking...", r["text"])

    def test_extract_code(self):
        self.assertEqual(prompts.extract_code("hi\n```hb\nx = cube(1)\n```\n", "hb"), ("x = cube(1)\n", True))
        code, ok = prompts.extract_code("```\nimport bpy\n```\n```python\nprint(1)\n```", "bpy")
        self.assertEqual((code, ok), ("print(1)\n", False))
        self.assertEqual(prompts.extract_code("no code here", "hb")[1], False)

    def test_sanitize(self):
        wd = "/private/tmp/x/work/run/t0"
        s = run_eval.sanitize_error(f'File "{wd}/candidate.py", line 3\n  File "/Users/someone/venv/lib/python3.11/site-packages/bpy/ops.py"', wd)
        self.assertNotIn("/Users/", s)
        self.assertNotIn("/private/", s)
        self.assertIn("<site-packages>/bpy/ops.py", s)

    def test_spend_guard_refuses(self):
        rc = run_eval.main(["--models", "anthropic:claude-opus-5-5", "--tasks", "hs04", "--run", "_test_guard"])
        self.assertEqual(rc, 2)
        self.assertFalse(os.path.exists(os.path.join(run_eval.RESULTS, "_test_guard")))
        rc = run_eval.main(["--models", "anthropic:claude-opus-5-5", "--tasks", "hs04", "--run", "_test_guard", "--approve-spend", "0.0001"])
        self.assertEqual(rc, 2)  # mid estimate above the approved budget

    def test_end_to_end_paid_path_on_localhost(self):
        run = "_test_mock_e2e"
        d = os.path.join(run_eval.RESULTS, run)
        shutil.rmtree(d, ignore_errors=True)
        try:
            rc = run_eval.main(["--models", "anthropic:claude-opus-5-5,openai:gpt-6.2-astra,google:gemini-4-carbon",
                                "--tasks", "hs04", "--run", run, "--approve-spend", "5", "--jobs", "3"])
            self.assertEqual(rc, 0)
            recs = [json.loads(l) for l in open(os.path.join(d, "attempts.jsonl"))]
            self.assertEqual(len(recs), 6)
            self.assertTrue(all(r["pass_at_1"] for r in recs), [r["turns"][0]["metrics"].get("fail_reason") for r in recs])
            a = [r for r in recs if r["provider"] == "anthropic"][0]
            self.assertAlmostEqual(a["cost_usd"], 1234 * 4 / 1e6 + 2000 * 20 / 1e6, places=6)
            self.assertEqual(a["turns"][0]["usage_source"], "api")
            s = json.load(open(os.path.join(d, "summary.json")))
            self.assertEqual(len(s["overall"]), 6)
            # budget stop: a budget smaller than one call's cost lets exactly the in-flight calls through
            shutil.rmtree(d, ignore_errors=True)
            rc = run_eval.main(["--models", "anthropic:claude-opus-5-5", "--tasks", "hs04,hs05", "--run", run,
                                "--approve-spend", "0.03", "--force-budget", "--jobs", "1"])
            recs = [json.loads(l) for l in open(os.path.join(d, "attempts.jsonl"))]
            self.assertEqual(sum(r["status"] == "ok" for r in recs), 1)
            self.assertEqual(sum(r["status"] == "skipped_budget" for r in recs), 3)
        finally:
            shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)

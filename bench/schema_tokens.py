#!/usr/bin/env python3
"""Size of the MCP tool list in tokens, as the README states it ("about N schema tokens").

Runs `neoblender mcp`, asks for tools/list and counts the tools' JSON (json.dumps, as bench/run_bench.py prints it)
with tiktoken's o200k_base when it is installed (`pip install tiktoken`, as bench/eval uses), else estimates from the
character count. crates/neoblender-cli/tests/doc_drift.rs checks the README figures against
chars / CHARS_PER_TOKEN; when this script's measured ratio moves, update that constant.

    python3 bench/schema_tokens.py [path/to/neoblender]
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHARS_PER_TOKEN = 3.376  # keep in step with doc_drift.rs


def tools(binary):
    reqs = "\n".join(json.dumps(r) for r in [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
    ]) + "\n"
    out = subprocess.run([str(binary), "mcp"], input=reqs, capture_output=True, text=True, check=True).stdout
    for line in out.splitlines():
        msg = json.loads(line)
        if msg.get("id") == 2:
            return msg["result"]["tools"]
    raise SystemExit("no tools/list answer")


def main():
    binary = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "target/release/neoblender"
    t = tools(binary)
    compact = json.dumps(t, separators=(",", ":"), ensure_ascii=False)
    estimate = len(compact) / CHARS_PER_TOKEN
    print(f"{len(t)} tools, {len(compact)} chars of compact JSON, estimate {estimate:.0f} tokens at {CHARS_PER_TOKEN} chars/token")
    try:
        import tiktoken
    except ImportError:
        print("tiktoken not installed: estimate only")
        return
    n = len(tiktoken.get_encoding("o200k_base").encode(json.dumps(t)))
    print(f"o200k_base: {n} tokens (json.dumps); measured ratio {len(compact) / n:.3f} chars/token")


if __name__ == "__main__":
    main()

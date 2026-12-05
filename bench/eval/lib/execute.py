"""Execute candidate programs (hb DSL or bpy Python) in an isolated work dir with a timeout."""

import json
import os
import re
import subprocess
import sys
import time

EVAL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(EVAL_DIR))
CONFIG = json.load(open(os.path.join(EVAL_DIR, "config", "eval.json")))


def _path(key, env):
    p = os.environ.get(env) or CONFIG[key]
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


HB_BIN = _path("hb_bin", "HB_BIN")
HBPROBE_BIN = _path("hbprobe_bin", "HBPROBE_BIN")
BPY_PYTHON = _path("bpy_python", "HB_EVAL_BPY_PYTHON")
HARNESS = os.path.join(EVAL_DIR, "lib", "bpy_harness.py")

# Optional macOS sandbox for untrusted model code: no network, writes only under the work dir / tmp.
SANDBOX_PROFILE = """(version 1)
(allow default)
(deny network*)
(deny file-write*)
(allow file-write* (subpath "{wd}") (subpath "/private/tmp") (subpath "/private/var/folders") (subpath "/dev"))
"""


def _sandboxed(cmd, wd):
    if os.environ.get("HB_EVAL_SANDBOX", "1") == "0" or sys.platform != "darwin" or not os.path.exists("/usr/bin/sandbox-exec"):
        return cmd
    real = os.path.realpath(wd)
    return ["/usr/bin/sandbox-exec", "-p", SANDBOX_PROFILE.format(wd=real)] + cmd


def _run(cmd, cwd, timeout, sandbox=False):
    if sandbox:
        cmd = _sandboxed(cmd, cwd)
    t = time.perf_counter()
    try:
        r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout, r.stderr, (time.perf_counter() - t) * 1000.0, False
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        err = e.stderr.decode() if isinstance(e.stderr, bytes) else (e.stderr or "")
        return -9, out, err, (time.perf_counter() - t) * 1000.0, True


LINT_KINDS = ("TOPO", "INTERSECT", "NEAR_GAP", "FRAME", "ANIM", "WARN")


def parse_lint(stdout):
    lines, on = [], False
    for ln in stdout.splitlines():
        if ln.startswith("LINT:"):
            on = ln.strip() != "LINT: CLEAN"
            continue
        if on:
            if ln.startswith(("EXPORT", "SCENE", "DONE", "STUDIO", "PATHTRACE")):
                on = False
                continue
            if ln.strip():
                lines.append(ln.strip())
    kinds = {}
    for ln in lines:
        k = re.split(r"[\[:@]", ln, 1)[0]
        kinds[k] = kinds.get(k, 0) + 1
    # "errors" = geometry/animation defects. FRAME (camera clipping) and NEAR_GAP (hint) are reported in
    # `kinds` but not counted: FRAME also fires on scripts that never declare a camera.
    errors = sum(v for k, v in kinds.items() if k in ("TOPO", "INTERSECT", "ANIM", "WARN"))
    return {"count": len(lines), "errors": errors, "kinds": kinds, "lines": lines[:20]}


def run_hb(code, wd, frames, timeout=None):
    timeout = timeout or CONFIG["timeouts"]["hb"]
    os.makedirs(wd, exist_ok=True)
    src = os.path.join(wd, "candidate.hb")
    with open(src, "w") as f:
        f.write(code)
    glb = os.path.join(wd, "output.glb")
    if os.path.exists(glb):
        os.remove(glb)
    rc, out, err, ms, to = _run([HB_BIN, "eval", "candidate.hb", "--out", "output.glb", "--lint"], wd, timeout)
    res = {"tool": "hb", "rc": rc, "wall_ms": round(ms, 2), "timeout": to, "stdout": out[-4000:], "stderr": err[-4000:]}
    res["lint"] = parse_lint(out)
    res["ran"] = rc == 0 and os.path.exists(glb) and os.path.getsize(glb) > 0
    if not res["ran"]:
        res["error"] = ("timeout after %ss" % timeout) if to else (err.strip() or out.strip() or f"exit {rc}")[-2000:]
        return res
    res["glb"] = glb
    facts = os.path.join(wd, "facts.json")
    prc, _, perr, _, _ = _run([HBPROBE_BIN, "candidate.hb", "--frames", ",".join(str(f) for f in frames), "--out", facts], wd, timeout)
    res["facts"] = facts if prc == 0 else None
    if prc != 0:
        res["probe_error"] = perr[-1000:]
    return res


def run_bpy(code, wd, frames, timeout=None, sandbox=True):
    timeout = timeout or CONFIG["timeouts"]["bpy"]
    os.makedirs(wd, exist_ok=True)
    src = os.path.join(wd, "candidate.py")
    with open(src, "w") as f:
        f.write(code)
    glb = os.path.join(wd, "output.glb")
    if os.path.exists(glb):
        os.remove(glb)
    facts = os.path.join(wd, "facts.json")
    cmd = [BPY_PYTHON, HARNESS, src, "--workdir", wd, "--facts", facts, "--frames", ",".join(str(f) for f in frames)]
    rc, out, err, ms, to = _run(cmd, wd, timeout, sandbox=sandbox)
    res = {"tool": "bpy", "rc": rc, "wall_ms": round(ms, 2), "timeout": to, "stdout": out[-4000:], "stderr": err[-4000:],
           "lint": None}
    fj = None
    if os.path.exists(facts):
        try:
            fj = json.load(open(facts))
        except ValueError:
            fj = None
    if fj:
        res["script_ms"] = round(fj.get("run_ms", 0.0), 2)
        res["import_ms"] = round(fj.get("import_ms", 0.0), 2)
    has_glb = os.path.exists(glb) and os.path.getsize(glb) > 0
    res["ran"] = rc == 0 and has_glb
    if not res["ran"]:
        if to:
            res["error"] = "timeout after %ss" % timeout
        elif fj and fj.get("error"):
            res["error"] = fj["error"][-2000:]
        elif rc == 0 and not has_glb:
            res["error"] = "script finished but did not write output.glb in the working directory"
        else:
            res["error"] = (err.strip() or out.strip() or f"exit {rc}")[-2000:]
        return res
    res["glb"] = glb
    res["facts"] = facts if fj else None
    return res


def run(tool, code, wd, frames, timeout=None):
    return run_hb(code, wd, frames, timeout) if tool == "hb" else run_bpy(code, wd, frames, timeout)

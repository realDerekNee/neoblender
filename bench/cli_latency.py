"""Wall time of one-shot CLI renders: in-process (cold, NEOBLENDER_DAEMON=0) vs a warm `neoblender daemon`.

    cargo build --release -p neoblender-cli --bin neoblender
    python3 bench/cli_latency.py --out results_dir [--runs 15] [--bin target/release/neoblender]

Cold and warm runs alternate (ABAB...) so drifting GPU load from other processes hits both alike; one run of
each is discarded first (OS shader cache, page cache). Every run's PNG must be byte-identical to the first cold
one and its --json report equal modulo timing fields (`ms`, `*_ms`); the daemon's `served` counter must show
that warm runs really went through it. A private socket directory is used, so a daemon of your own is not
touched. A final pass with NB_DEBUG=1 (a separate daemon started with the same setting) records per-phase
timings for the breakdown. Writes cli_latency.json and cli_latency.md into the output directory."""

import hashlib, json, os, statistics, subprocess, sys, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
args = sys.argv[1:]


def opt(name, default):
    return args[args.index(name) + 1] if name in args else default


BIN = str(Path(opt("--bin", ROOT / "target" / "release" / "neoblender")).resolve())
RUNS = int(opt("--runs", "15"))
OUT = Path(opt("--out", ROOT / "bench" / "results" / "cli_latency"))
OUT.mkdir(parents=True, exist_ok=True)
WORK = Path(tempfile.mkdtemp(prefix="nb-cli-lat-"))
SOCK = WORK / "sock"
SOCK_DEBUG = WORK / "sock-debug"
BASE_ENV = {k: v for k, v in os.environ.items() if not k.startswith(("NB_", "HB_", "NEOBLENDER_DAEMON"))}


def run(argv, env=None, cwd=ROOT, stdin=None):
    e = {**BASE_ENV, "NEOBLENDER_DAEMON_DIR": str(SOCK), **(env or {})}
    t = time.perf_counter()
    p = subprocess.run([BIN] + argv, cwd=cwd, env=e, capture_output=True, input=stdin)
    return time.perf_counter() - t, p


def untimed(v):
    if isinstance(v, dict):
        return {k: untimed(x) for k, x in v.items() if k != "ms" and not k.endswith("_ms")}
    if isinstance(v, list):
        return [untimed(x) for x in v]
    return v


def daemon(op, sock=SOCK, env=None):
    _, p = run(["daemon", op, "--json"], env=dict({"NEOBLENDER_DAEMON_DIR": str(sock)}, **(env or {})))
    return json.loads(p.stdout)["daemon"]


# An IR scene for `neoblender render`: the native bpy example's capture.
IR = WORK / "bpy_scene.json"
_, p = run(["bpy", "examples/05_bpy_compat.py", "--native-only", "--ir", str(IR), "--json"], env={"NEOBLENDER_DAEMON": "0"})
assert IR.is_file(), p.stderr.decode()

CASES = [
    ("eval flange 640x480 16spp", ["eval", "examples/01_precision_flange.nb", "-W", "640", "-H", "480", "-s", "16"]),
    ("eval flange 1280x720 32spp", ["eval", "examples/01_precision_flange.nb", "-W", "1280", "-H", "720", "-s", "32"]),
    ("eval turntable 640x480 16spp", ["eval", "examples/02_studio_product_turntable.nb", "-W", "640", "-H", "480", "-s", "16"]),
    ("render IR 640x480 16spp", ["render", str(IR), "-W", "640", "-H", "480", "-s", "16"]),
    ("eval flange no render", ["eval", "examples/01_precision_flange.nb"]),
]


def stats(xs):
    xs = sorted(xs)
    q = statistics.quantiles(xs, n=10) if len(xs) >= 4 else [xs[0]] * 9
    return dict(median_ms=1e3 * statistics.median(xs), p10_ms=1e3 * q[0], p90_ms=1e3 * q[-1],
                min_ms=1e3 * xs[0], max_ms=1e3 * xs[-1], n=len(xs))


def main():
    spawn = []
    for _ in range(RUNS):
        dt, _ = run(["--version"])
        spawn.append(dt)
    st = daemon("start")
    print(f"daemon ready: pid {st['pid']}, warm-up {st['warm_ms']:.0f} ms, gpu {st.get('gpu')}", flush=True)
    results = dict(bin=BIN, runs=RUNS, gpu=st.get("gpu"), daemon_warm_up_ms=st["warm_ms"],
                   process_spawn=stats(spawn), cases={})
    try:
        for name, base in CASES:
            png = WORK / "out.png"
            argv = base + (["--pathtrace", str(png)] if "no render" not in name else []) + ["--json"]
            ref_png = ref_json = None
            cold, warm, warm_inner, cold_inner = [], [], [], []
            identical = True
            served0 = daemon("status")["served"]
            for i in range(RUNS + 1):
                for mode in ("cold", "warm"):
                    if png.exists():
                        png.unlink()
                    dt, p = run(argv, env={"NEOBLENDER_DAEMON": "0"} if mode == "cold" else None)
                    assert p.returncode == 0, (name, mode, p.stderr.decode())
                    rep = json.loads(p.stdout)
                    digest = hashlib.sha256(png.read_bytes()).hexdigest() if png.exists() else None
                    if ref_json is None:
                        ref_png, ref_json = digest, untimed(rep)
                    elif digest != ref_png or untimed(rep) != ref_json:
                        identical = False
                        print(f"  MISMATCH {name} {mode} run {i}: png {digest} vs {ref_png}", flush=True)
                    if i == 0:
                        continue  # discard the first pair
                    (cold if mode == "cold" else warm).append(dt)
                    (cold_inner if mode == "cold" else warm_inner).append(rep["wall_ms"] / 1e3)
            served = daemon("status")["served"] - served0
            row = dict(cold=stats(cold), warm=stats(warm), cold_inner=stats(cold_inner), warm_inner=stats(warm_inner),
                       identical_png_and_json=identical, warm_runs_via_daemon=served, png_sha256=ref_png,
                       speedup=statistics.median(cold) / statistics.median(warm))
            results["cases"][name] = row
            print(f"{name:32s} cold {row['cold']['median_ms']:6.1f} ms [{row['cold']['p10_ms']:.1f}-{row['cold']['p90_ms']:.1f}]"
                  f"  warm {row['warm']['median_ms']:6.1f} ms [{row['warm']['p10_ms']:.1f}-{row['warm']['p90_ms']:.1f}]"
                  f"  x{row['speedup']:.2f}  identical={identical} via_daemon={served}/{RUNS + 1}", flush=True)
            assert served == RUNS + 1, f"{name}: only {served} of {RUNS + 1} warm runs went through the daemon"
        results["breakdown"] = breakdown()
    finally:
        daemon("stop")
    (OUT / "cli_latency.json").write_text(json.dumps(results, indent=1))
    write_md(results)
    print(f"wrote {OUT / 'cli_latency.json'} and {OUT / 'cli_latency.md'}")


def breakdown():
    """Per-phase timings (NB_DEBUG=1) of the first case, cold vs warm, median over RUNS."""
    env = {"NB_DEBUG": "1", "NEOBLENDER_DAEMON_DIR": str(SOCK_DEBUG)}
    daemon("start", SOCK_DEBUG, env={"NB_DEBUG": "1"})
    try:
        name, base = CASES[0]
        argv = base + ["--pathtrace", str(WORK / "dbg.png"), "--json"]
        out = {"cold": {}, "warm": {}}
        for i in range(RUNS + 1):
            for mode in ("cold", "warm"):  # alternating, like the main pass
                phases = out[mode]
                e = dict(env, NEOBLENDER_DAEMON="0") if mode == "cold" else env
                dt, p = run(argv, env=e)
                if i == 0:
                    continue
                phases.setdefault("client wall", []).append(dt * 1e3)
                phases.setdefault("in-command wall_ms", []).append(json.loads(p.stdout)["wall_ms"])
                phases.setdefault("eval_ms", []).append(json.loads(p.stdout).get("eval_ms", 0))
                for line in p.stderr.decode().splitlines():
                    if not line.startswith("hb: ") or " ms" not in line:
                        continue
                    key, rest = line[4:].split("  ", 1) if "  " in line[4:] else (line[4:], "")
                    try:
                        ms = float(rest.split()[0])
                    except (ValueError, IndexError):
                        continue
                    phases.setdefault(key.strip(), []).append(ms)
        return {mode: {k: statistics.median(v) for k, v in ph.items()} for mode, ph in out.items()}
    finally:
        daemon("stop", SOCK_DEBUG)


def write_md(r):
    L = [f"# CLI latency: in-process vs warm daemon", "",
         f"`{r['bin']}`, GPU {r['gpu']}, {r['runs']} alternating runs per mode (first pair discarded), "
         f"daemon warm-up {r['daemon_warm_up_ms']:.0f} ms. Spread = p10-p90.", "",
         f"Process spawn (`neoblender --version`): median {r['process_spawn']['median_ms']:.1f} ms", "",
         "| case | cold median | cold p10-p90 | warm median | warm p10-p90 | speedup | identical | via daemon |",
         "|---|---|---|---|---|---|---|---|"]
    for name, c in r["cases"].items():
        L.append(f"| {name} | {c['cold']['median_ms']:.1f} ms | {c['cold']['p10_ms']:.1f}-{c['cold']['p90_ms']:.1f} | "
                 f"{c['warm']['median_ms']:.1f} ms | {c['warm']['p10_ms']:.1f}-{c['warm']['p90_ms']:.1f} | "
                 f"x{c['speedup']:.2f} | {c['identical_png_and_json']} | {c['warm_runs_via_daemon']}/{r['runs'] + 1} |")
    L += ["", "Inside the command (`wall_ms` of the --json report) vs client wall time:", "",
          "| case | cold in-command | warm in-command | warm client overhead |", "|---|---|---|---|"]
    for name, c in r["cases"].items():
        L.append(f"| {name} | {c['cold_inner']['median_ms']:.1f} ms | {c['warm_inner']['median_ms']:.1f} ms | "
                 f"{c['warm']['median_ms'] - c['warm_inner']['median_ms']:.1f} ms |")
    b = r.get("breakdown")
    if b:
        L += ["", f"Phase breakdown, {CASES[0][0]} (NB_DEBUG=1 adds GPU syncs, medians):", "",
              "| phase | cold ms | warm ms |", "|---|---|---|"]
        for k in sorted(set(b["cold"]) | set(b["warm"]), key=lambda k: -b["cold"].get(k, b["warm"].get(k, 0))):
            c, w = b["cold"].get(k), b["warm"].get(k)
            L.append(f"| {k} | {'' if c is None else f'{c:.2f}'} | {'' if w is None else f'{w:.2f}'} |")
    (OUT / "cli_latency.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()

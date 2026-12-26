"""Check CI provenance offline, then require a fresh, guarded Metal trace on both sides."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

from compare import ROOT, PACED, check, clean_env, digest, studio_fifo, write
from plan import data
from scene_profile import flag, require_effective
from still_build import validate

CONTEXT = Path.home() / "Documents/.neoblender-context"
FLOOR = 4_000_000_000
BINS = ("neoblender", "gpu_bench", "instanced", "production")
SIDES = ("main", "candidate")


def verify_package(args, *, candidate_only=False):
    pair = args.artifacts
    sums = {}
    for line in (pair / "SHA256SUMS").read_text().splitlines():
        sha, name = line.split("  ", 1)
        file = pair / name
        check(name not in sums and file.resolve().is_relative_to(pair) and file.is_file()
              and not file.is_symlink() and digest(file) == sha, f"bad package entry {name}")
        sums[name] = sha
    toolchain = (pair / "toolchain.txt").read_text()
    check(toolchain.split()[0] == args.run and "aarch64-apple-darwin" in toolchain
          and "--release --locked" in toolchain and "toolchain.txt" in sums, "unexpected toolchain")
    report = dict(run=args.run, toolchain=toolchain, files=sums, revisions={}, guards={})
    for side in (("candidate",) if candidate_only else SIDES):
        folder = pair / side
        sha = (folder / "revision").read_text().strip()
        check(sha == getattr(args, side) and side + "/revision" in sums, "wrong source revision")
        report["revisions"][side] = sha
        patch = side + "/no-retry.patch"
        check(patch in sums and any(line.startswith("+") and 'var_os("NB_BENCH_STOP_ON_RESET").is_none()' in line
                                    for line in (pair / patch).read_text().splitlines()),
              "missing incomplete-command retry protection")
        for name in ("libnbmesh.dylib", "libnbplanes.dylib"):
            file = folder / name
            check(side + "/" + name in sums and file.read_bytes()[:8] == bytes.fromhex("cffaedfe0c000001"),
                  "missing native helper: " + name)
            subprocess.run(["/usr/bin/codesign", "--verify", str(file)], check=True)
        for name in BINS:
            file = folder / name
            check(side + "/" + name in sums and os.access(file, os.X_OK), "missing executable " + name)
            raw = file.read_bytes()
            check(raw[:8] == bytes.fromhex("cffaedfe0c000001") and all(
                needle in raw for needle in (b"NB_REVIEW_COMMANDS", b"NB_REVIEW_DEVICE", b"NB_REVIEW_LIMIT")),
                "missing arm64 executable or command instrumentation: " + str(file))
            if candidate_only:
                check(all(tag in raw for tag in (b"NB_REVIEW_POLICY", b"NB_REVIEW_AUDIT",
                                                   b"NB_REVIEW_BUSY", b"NB_REVIEW_SLOW")),
                      "missing Studio pressure guard " + name)
            subprocess.run(["/usr/bin/codesign", "--verify", str(file)], check=True)
        names = ["metal_pt", "metal_post"]
        if side == "candidate":
            names.extend(["still_base", "still_packed", "still_simple"])
            check(sums["candidate/shaders/still.defines"] ==
                  digest(ROOT / "crates/neoblender-render/src/metal_pt/still.defines"), "shader flags changed")
        for name in names:
            path = folder / "shaders" / (name + ".metallib")
            check(str(path.relative_to(pair)) in sums and path.read_bytes().startswith(b"MTLB"),
                  f"invalid Metal library {path}")
    if not candidate_only:
        check(all(sums["main/"+n] != sums["candidate/"+n] for n in ("neoblender", "gpu_bench")),
              "duplicate package")
    return report


class Floor:
    def __init__(self, queue):
        self.queue = queue

    def attach(self, tag, pid):
        self.queue.check_space()

    def wait(self, proc, timeout):
        self.queue.check_space()
        proc.wait(timeout=min(.25, timeout))


def receipt_text(log):
    # `archive.fallback: false` is a success flag in the instanced JSON.
    return re.sub(r'"fallback"\s*:\s*false(?=\s*[,}])', '', log)


def verify_device(log):
    dev, = re.findall(r"^NB_REVIEW_DEVICE rt=1 limit_ms=100 name=(.+) registry=(\d+)$", log, re.M)
    cmd, = re.findall(r"^NB_REVIEW_COMMANDS count=(\d+) peak_ms=([\d.]+) submitted=(\d+)$", log, re.M)
    check(int(cmd[0]) == int(cmd[2]) > 0 and 0 < float(cmd[1]) < 100, "invalid command receipt")
    check(not re.search(r"NB_REVIEW_LIMIT|retrying|fallback|falling back|using CPU|GPU failed", receipt_text(log), re.I),
          "retry or fallback")
    return dict(name=dev[0], registry=dev[1], commands=int(cmd[0]), peak_ms=float(cmd[1]))


def probe(args, report):
    q = studio_fifo(CONTEXT).Queue(args.out, minimum=FLOOR)
    env = dict(clean_env(), **PACED, BENCH_REQUIRE_GPU="1", BENCH_DEVICE="gpu", NB_DEBUG="1",
               NB_REVIEW_GUARD_MS="100", NB_STILL_METALLIB="1", DENOISE="0", NB_WAVEFRONT="1",
               NB_RENDER_CORE="0", NB_CORE_TRACE="0", HOME=str(args.out),
               TMPDIR=str(args.out), NB_CACHE_DIR=str(args.out / "cache"))
    saved = data(ROOT / "bench/unified/controls.json")["phone_dark"]
    scene = ROOT / "bench/scenes/q01_glass_transmission.nb"
    with q.take("pair-rt-preflight") as t:
        t.memory = Floor(q)
        try:
            info = t.call("inventory", [args.artifacts / "candidate/gpu_bench", "still-build-info"], env)
            receipt, = re.findall(r"^[a-f0-9]{64}:\d+:\d+:\d+$", info, re.M)
            compiled = validate(receipt, report["files"]["toolchain.txt"])
            for key, size in compiled["bytes"].items():
                path = args.artifacts / "candidate/shaders" / f"still_{key}.metallib"
                check(path.stat().st_size == int(size), "mismatched embedded shader length")
            report["embedded"] = compiled
            for side in SIDES:
                opts = env.copy()
                home = args.out / ("home-" + side)
                home.mkdir()
                opts.update(HOME=str(home), NB_CACHE_DIR=str(home / "cache"))
                if side == "candidate":
                    opts["NB_SCENE_TRANSPORT"] = flag(saved)
                log = t.call(side, [args.artifacts / side / "gpu_bench", "still", scene,
                                    160, 96, 8, 1, args.out / side], opts)
                row, = [json.loads(s) for s in log.splitlines() if s.startswith("{") and '"first_ms"' in s]
                check(row["device"] == "metal" and row["w"] == 160 and row["h"] == 96, "wrong trace device")
                event = verify_device(log)
                if side == "candidate":
                    require_effective(log, saved)
                    m = re.search(r"nb: embedded still base bytes=(\d+) ok=true", log)
                    check(m and int(m[1]) == int(compiled["bytes"]["base"]), "missing matched precompiled base")
                    event["profile"] = flag(saved)
                else:
                    check("hb: metal library " not in log, "unexpected runtime build of the baseline shader")
                event["backend"] = row["device"]
                report["guards"][side] = event
                q.check_space()
        finally:
            t.memory = None
    check(len({v["registry"] for v in report["guards"].values()}) == 1, "devices differ")
    report["status"] = "device_verified"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    for key in ("run", "candidate", "main"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--probe", action="store_true", help="queue one tiny hardware check")
    args = parser.parse_args()
    args.artifacts = args.artifacts.resolve()
    args.out = args.out.resolve()
    # The floor is for rendering. Static inspection never launches a packaged executable.
    if args.probe:
        check(shutil.disk_usage(args.out.parent).free >= FLOOR, "less than 4 GB")
    args.out.mkdir()
    report = verify_package(args)
    report["status"] = "package_verified"
    try:
        if args.probe:
            probe(args, report)
    except BaseException as e:
        report.update(status="stopped", error=str(e))
        raise
    finally:
        write(args.out / "checks.json", report)
        print(report["status"], report["revisions"], report["guards"])


if __name__ == "__main__":
    main()

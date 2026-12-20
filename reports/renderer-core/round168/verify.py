"""Read the archived receipts, optionally compare local Git objects. No rendering."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parent
HANG = "kIOGPUCommandBufferCallbackErrorHang"


def check(ok, message):
    if not ok:
        raise SystemExit("FAIL " + message)


def read(folder, name):
    return json.loads((folder / name).read_text())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def lease(folder, pid):
    lines = (folder / "FIFO.log").read_text().splitlines()
    check([line.split()[2:6] for line in lines] == [
        [op, "nb-render-core", "pid", str(pid)] for op in ("take", "free")
    ], f"lease {pid}")
    rejected = read(folder, "rejected.json")
    check(rejected.get("holder", rejected.get("owner")) == pid, folder.name)
    check(int(rejected["clock"].split()[-1]) == pid, "clock owner")


def junk():
    p = ROOT / "junk"
    lease(p, 75433)
    build = read(p, "build.json")
    plan = read(p, "plan.json")
    check(plan["revision"] == build["version"] and build["work"] == 262144, "build")
    with zipfile.ZipFile(p / "patches.zip") as z:
        for file, key in [("round162/instanced.patch", "parent"),
                          ("round163/bounded-v2.patch", "change")]:
            check(digest(z.read(file)) == build[key], file)
    cmd = read(p, "cmd.json")
    check(cmd["argv"][-4:] == ["8", "26713", "3", "A"], "Junk Shop command")
    check(cmd["flags"]["NB_TRIAL_VECTOR_SUPPORT"] == "0", "A flags")
    capture = read(p, "capture.json")
    other = read(p, "integrated-controls.json")
    check(capture["hash"] == other["native_sha"] and all(
        capture[k] == other[k] for k in ("camera", "stats", "frame")
    ), "export comparison")
    w, h = capture["width"], capture["height"]
    paths = read(p, "paths.json")
    a, b = paths["previous_completed_26713A"], paths["integrated_76247"]
    for run in (a, b):
        check((run["width"], run["height"], run["sample_group"]) == (2160, 1080, 4)
              and run["metal_rt"] and not run["scattering"], "route")
    check(a["effective_controls"] == b["effective_controls"], "controls")
    height = h * a["sample_group"]
    rows = (a["direct_limit"] // w) & ~7
    check(rows == 120 and height == 36 * rows, "row segmentation")
    limits = read(p, "first-limits.json")
    check(limits["dispatches"] == 36 * 2 * 2 * 3 and limits["max_paths"] == rows * w,
          "previous completed A")
    log = (p / "run.log").read_text()
    check(HANG in log and re.findall(r"^samples (\d+)", log, re.M) == ["4", "8"], "Hang")
    integrated = read(p, "integrated-command.json")
    log = (p / "integrated.log").read_text()
    check(integrated["owner"] == "76247" and
          integrated["command"][-4:] == ["32", "17431", "3", "trial"] and
          log.count("samples 32 GPU") == 3 and "end 76247 0" in log, "R14 evidence")
    print("PASS Junk Shop 75433 / same export 76247, different submissions")


def prepared(key, pid, seed, width, block, step, number):
    p = ROOT / key
    lease(p, pid)
    cmd = read(p, "command.json")
    rec, flags = cmd["job_record"], cmd["flags"]
    job = rec["job"]
    check(cmd["holder"] == pid and json.loads(cmd["argv"][1]) == job, key + " argv")
    check((job["name"], job["seed"], job["spp"], job["runs"]) == (key, seed, 128, 5)
          and cmd["scene"]["width"] == width and job["height"] == 360, "prepared job")
    check(flags["NB_CORE_BANDS"] == "bounded" and
          flags.get("NB_CORE_PACED") == ("1" if key == "classroom" else None),
          "band controls")
    check(flags["CORE_COMPARE_RR"] == "late" and
          flags["NB_CORE_SOBOL4"] == flags["NB_CORE_REFLECT_SUPPORT"] == "0", "switches")
    data = (p / "gpu.log").read_bytes()
    check(digest(data) == cmd["gpu_log_sha256"], "log checksum")
    log = data.decode()
    check(log.count("hb: gpu kernel") == 2 and
          log.count("ray limits traversal=0 shadow=0 bounce=0") == 2 and
          "sobol4=0 support=0" in log and "early_termination=false" in log and HANG in log,
          "completed runs and failure")
    groups = 360 // block
    sample, row = divmod(number - 1, groups)
    start, first = sample * step, row * block
    label = f"fused spp {start}..{start+step} rows {first}..{first+block}"
    check(log.count(f"({groups * (128 // step)} command buffers, {step} spp each)") == 2
          and f"command {number} failed (2) [{label}]" in log, key + " command index")
    print(f"PASS {key} {pid} / command {number} [{label}]")
    return cmd["production_sha256"]


def route(repo, ref):
    baseline = read(ROOT, "route.json")

    def git(*args):
        return subprocess.check_output(["git", "-C", repo, *args], text=True).strip()

    commit = git("rev-parse", "--verify", "--end-of-options", ref + "^{commit}")
    lines = git("ls-tree", commit, "--", *baseline["paths"]).splitlines()
    objects = {line.split("\t")[1]: line.split()[2] for line in lines}
    changed = [k for k, v in baseline["paths"].items() if objects.get(k) != v]
    check(not changed, "review changed or missing paths\n" + "\n".join(changed))
    manifest = git("show", commit + ":reports/renderer-integrated/r14/delivery.sha256")
    registered = {s.split()[1]: s.split()[0] for s in manifest.splitlines() if s.strip()}
    for name, expected in baseline["delivery_sha256"].items():
        path = name.replace("reports/renderer-integrated/r14/replay/rc14", ".integrate/rc14")
        data = subprocess.check_output(["git", "-C", repo, "show", commit + ":" + name])
        check(registered.get(path) == expected == digest(data), "release SHA " + name)
    print(f"PASS {commit} / {len(objects)} Git objects, "
          f"{len(baseline['delivery_sha256'])} release checksums")
    if commit != baseline["head"]:
        print("Different revision. Check for new launchers and configuration separately.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=".")
    parser.add_argument("--integrated", help="local integrated Git revision to compare")
    args = parser.parse_args()
    junk()
    first = prepared("monster", 57564, 42, 360, 360, 1, 19)
    second = prepared("classroom", 42086, 4523, 640, 8, 2, 2776)
    check(first == second, "prepared executable")
    check("linked light Light controlled falloff" in
          (ROOT / "monster/integrated-export.log").read_text(), "separate export failure")
    if args.integrated:
        route(args.repo, args.integrated)
    print("Historical evidence only. This is not a stability test.")

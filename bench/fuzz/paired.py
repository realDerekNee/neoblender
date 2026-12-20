"""Fail-closed dual render and replay. Uses R2's probe, profiles and scoring unchanged."""
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
AUDIT = ROOT / ".audit"
sys.path.insert(0, str(HERE.parent / "physics"))
import accept
from profiles import SEEDS, BASE, PROFILES, R5_PROFILES
from scenes import frames, generate, hdr, FAMILIES
import numpy as np

LOCK = Path(os.environ.get("NB_BENCH_LOCK", "/Users/dereknee/Documents/flowith-space/.gpu-bench.lock"))
sys.path.insert(0, str(HERE.parent / "core"))
import quiet
quiet.LOCK = LOCK
BLENDER = os.environ.get("BLENDER", "/Applications/Blender.app/Contents/MacOS/Blender")
PROFILE = dict(**BASE, **PROFILES["physics"])


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextlib.contextmanager
def lease():
    # Serialize our workers locally, including cooldown across restarts. Never
    # unlink a stale PID ourselves: shlock is the authority for acquisition.
    stamp = AUDIT/"released"
    with (AUDIT/"fuzz-local.lock").open("a") as local:
        fcntl.flock(local, fcntl.LOCK_EX)
        if stamp.exists():
            time.sleep(max(0., float(stamp.read_text()) + 30.5 - time.time()))
        print("queued", time.ctime(), flush=True)
        pid = str(os.getpid())
        # Resolve shlock once. Avoid forking the process that holds all the
        # recipes and NumPy state at every hand-off on a busy shared Mac.
        shlock = shutil.which("shlock")
        if not shlock:
            raise FileNotFoundError("shlock")
        command = [shlock, "-f", str(LOCK), "-p", pid]
        env = dict(os.environ)
        while True:
            child = os.posix_spawn(shlock, command, env)
            _, status = os.waitpid(child, 0)
            if status == 0:
                break
            if os.waitstatus_to_exitcode(status) != 1:
                raise RuntimeError("shlock failed")
            if LOCK.exists():
                quiet.wait_for_slot()
        try:
            print("leased", time.ctime(), flush=True)
            yield
        finally:
            if LOCK.exists() and LOCK.read_text().strip() == pid:
                LOCK.unlink()
            stamp.write_text(str(time.time()))
            print("released", time.ctime(), flush=True)


def settings(profile, volume_bounces):
    if volume_bounces not in (0, 1):
        raise ValueError("only one additional volume bounce is supported")
    # Old plans, including their frame metadata and scores, are immutable.
    # Version both new names to prevent accidental reuse of a historical film.
    if profile in ("product6", "control6"):
        rules = PROFILES[profile[:-1]]
    else:
        rules = R5_PROFILES[profile]
    return {**BASE, **rules, "volume_bounces": volume_bounces}


def r6_probe(probe):
    return b"LEGACY_TRANSPORT" in (AUDIT/probe).read_bytes()


def flags(device, profile, volume_bounces, cycles_bsdf):
    result = {}
    if cycles_bsdf and profile != "physics":
        raise ValueError("directional override is only valid on the reference path")
    if profile == "physics":
        result.update(NB_PHYSICS_REFERENCE="1")
        if device == "metal":
            result.update(NB_RENDER_CORE="1", NB_WAVEFRONT="1")
        if cycles_bsdf:
            result["NB_CYCLES_BSDF"] = "1"
    elif profile in ("control", "control6"):
        result.update(NB_PHYSICS_UNCLAMPED="1")
    elif profile not in ("product", "product6"):
        raise ValueError(profile)
    if volume_bounces:
        if device != "metal" or volume_bounces != 1 or profile != "physics":
            raise ValueError("volume extension requires the Metal reference path")
        result["NB_VOLUME_BOUNCES"] = "1"
    return result


def prepare(out, recipes, *, profile="physics", volume_bounces=0, cycles_bsdf=False):
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out/"recipes.json").write_text(json.dumps(recipes))
    cases = {}
    for name, v in recipes.items():
        if v.get("volume_bounces", 0) != volume_bounces:
            raise ValueError("volume setting mismatch")
        if not name.isidentifier() or not name.isascii():
            raise ValueError(name)
        if 'pattern' in v["world"]:
            pattern = v["world"]["pattern"]
            (out/(pattern+".hdr")).write_bytes(hdr(pattern))
        for taps in zip(*(frames(v, s, out) for s in SEEDS), strict=True):
            for seed, c in zip(SEEDS, taps, strict=True):
                key = f'{name}_{c["seed"]-seed}'
                cases[f"{key}_{seed}"] = dict(c, frame_id=key)
    job = dict(profile=profile, cycles=settings(profile, volume_bounces), cases=cases, reciprocity={})
    (out/"plan.json").write_text(json.dumps(job))
    return job


@contextlib.contextmanager
def render_batch():
    """Prepare all inputs first, then run a bounded list of rendering jobs back-to-back."""
    jobs = []
    yield jobs
    if jobs:
        with lease():
            for job in jobs:
                job()
        for job in jobs:
            if hasattr(job, "join_films"):
                job.join_films()


def partitions(plan, count):
    """Keep the two seeds for a frame together, including each shutter stratum."""
    outputs = [dict(plan, cases={}) for _ in range(count)]
    assignment = {}
    for name, case in plan["cases"].items():
        slot = assignment.setdefault(case["frame_id"], len(assignment) % count)
        outputs[slot]["cases"][name] = case
    return [p for p in outputs if p["cases"]]


def run(out, binaries, *, device="metal", cycles=True, batch=None, workers=1,
        profile="physics", volume_bounces=0, cycles_bsdf=False):
    out = out.resolve()
    env = {k:v for k,v in os.environ.items() if not k.startswith(("NB_", "HB_"))}
    env.update(RAYON_NUM_THREADS="5", **flags(device, profile, volume_bounces, cycles_bsdf))
    if json.loads((out/"plan.json").read_text())["cycles"] != settings(profile, volume_bounces):
        raise ValueError("profile mismatch")
    cmd = [BLENDER, "-b", "--factory-startup", "--python-exit-code", "2", "-P",
           str(HERE/"reference.py"), "--", str(out/"plan.json")]
    sss = any(o.get("node") == "sss" for v in json.loads((out/"recipes.json").read_text()).values()
              for o in v["objects"].values())
    for b in binaries:
        if not b.isidentifier() or not b.isascii():
            raise ValueError(b)
        if profile != "physics" and profile.endswith("6") != r6_probe(b):
            raise ValueError(f"product transport mismatch: {b} cannot run {profile}")
        # Earlier probes silently ignore these switches. Never count them
        # as running the requested extension in a new campaign.
        for opt, enabled in (("VOLUME_BOUNCES",volume_bounces), ("CYCLES_BSDF",cycles_bsdf)):
            if enabled and opt.encode() not in (AUDIT/b).read_bytes():
                raise ValueError(f"probe {b} lacks {opt}")
        if sss and (device != "metal" or not (AUDIT/(b+".sss")).exists()
                    or (AUDIT/(b+".sss")).read_text() != (AUDIT/(b+".sha")).read_text()):
            raise ValueError("SSS requires an extended Metal probe")
    if cycles:
        (out/"reference.sha").write_text(digest(HERE/"reference.py"))
    elif (out/"reference.sha").read_text() != digest(HERE/"reference.py"):
        raise ValueError("Cycles source changed")
    for b in binaries:
        dest = out/b
        dest.mkdir()
        (dest/"source.json").write_text(json.dumps(dict(commit=(AUDIT/(b+".sha")).read_text().strip(),
            binary=digest(AUDIT/b), env={k:v for k,v in env.items() if k.startswith("NB_")}, device=device)))
    if not 1 <= workers <= 4:
        raise ValueError("invalid worker count")
    tasks = []
    if cycles and workers > 1:
        plan = json.loads((out/"plan.json").read_text())
        for i, part in enumerate(partitions(plan, workers)):
            folder = out/f"cycles-{i}"
            folder.mkdir()
            (folder/"plan.json").write_text(json.dumps(part))
            tasks.append((folder, part))
    elif cycles:
        tasks.append((out, None))

    def execute():
        with contextlib.ExitStack() as stack:
            def stream(path):
                return stack.enter_context(path.open("w"))
            if any(digest(AUDIT/b) != json.loads((out/b/"source.json").read_text())["binary"] for b in binaries):
                raise ValueError("probe changed in queue")
            if digest(HERE/"reference.py") != (out/"reference.sha").read_text():
                raise ValueError("reference changed in queue")
            procs = []
            try:
                for folder, _ in tasks:
                    invocation = cmd[:-1] + [str(folder/"plan.json")]
                    procs.append(sp.Popen(invocation, stdout=stream(folder/"cycles.log"),
                                          stderr=sp.STDOUT, env=env))
                for b in binaries:
                    dest = out/b
                    sp.run([str(AUDIT/b), str(out/"plan.json"), str(dest), device],
                           stdout=stream(dest/"data.jsonl"), stderr=stream(dest/"run.log"),
                           env=env, check=True, timeout=600)
                for proc, (folder, _) in zip(procs, tasks, strict=True):
                    if proc.wait(timeout=600):
                        raise RuntimeError(f"Cycles failed: {folder}/cycles.log")
            finally:
                for proc in procs:
                    if proc.poll() is None:
                        proc.terminate()
                        proc.wait()

    def join_films():
        actual = {}
        for folder, part in tasks:
            if json.loads((folder/"plan.json").read_text()) != part:
                raise ValueError("changed worker inputs")
            meta = json.loads((folder/"actual.json").read_text())
            if meta.keys() != part["cases"].keys() or actual.keys() & meta.keys():
                raise ValueError("incomplete Cycles shard")
            actual.update(meta)
            for k in meta:
                (folder/(k+".f32")).rename(out/(k+".f32"))
        if actual.keys() != plan["cases"].keys():
            raise ValueError("dropped frames")
        (out/"actual.json").write_text(json.dumps(actual))

    if cycles and workers > 1:
        execute.join_films = join_films

    if batch is None:
        with render_batch() as jobs:
            jobs.append(execute)
    else:
        batch.append(execute)


def collect(out, recipes, b, *, save=True, relocated=False, profile="physics", volume_bounces=0,
            cycles_bsdf=False, control=None, capture=None):
    out = out.resolve()
    job = json.loads((out/"plan.json").read_text())
    actual = json.loads((out/"actual.json").read_text())
    dest = out/b
    source = json.loads((dest/"source.json").read_text())
    log = (dest/"run.log").read_text()
    if any(w in log for w in ("unavailable", "Metal retry", "could not be read")):
        raise ValueError(f"Fallback: {dest}")
    rows = [json.loads(r) for r in (dest/"data.jsonl").read_text().splitlines()]
    records = {r["name"]:r for r in rows}
    cases = job["cases"]
    expected = settings(profile, volume_bounces)
    if profile != "physics" or volume_bounces or cycles_bsdf:
        if source["env"] != flags(source["device"], profile, volume_bounces, cycles_bsdf):
            raise ValueError("kernel flags mismatch")
    if (job["profile"] != profile or job["cycles"] != expected or len(rows) != len(cases) or set(records) != set(cases)
            or set(actual) != set(cases)):
        raise ValueError("incomplete pair")
    result = {}
    for name, v in recipes.items():
        if v.get("volume_bounces", 0) != volume_bounces:
            raise ValueError("volume setting mismatch")
        pattern = v["world"].get("pattern")
        if pattern and (out/(pattern+".hdr")).read_bytes() != hdr(pattern):
            raise ValueError("HDR changed")
        films = [{}, {}]
        for seed in SEEDS:
            sums = [[], []]
            for c in frames(v, seed, out):
                key = f'{name}_{c["seed"]-seed}'
                k = f"{key}_{seed}"
                r, a = records[k], actual[k]
                if pattern and relocated:
                    # Do not access the archived absolute path. Verify the local
                    # bytes and accept relocation of just the directory.
                    stored = cases[k]["world"]["hdri_path"]
                    if not Path(stored).is_absolute() or Path(stored).name != pattern+".hdr":
                        raise ValueError(f"wrong HDR input {k}")
                    c["world"]["hdri_path"] = stored
                if (dict(c, frame_id=key) != cases[k] or
                        (r["spp"], r["seed"], r["device"], r["denoiser"]) !=
                        (c["spp"], c["seed"], source["device"], "none") or
                        a["settings"] != dict(expected, samples=c["spp"], seed=c["seed"]) or
                        a["device"] != "CPU" or not a["blender"].startswith("5.")):
                    raise ValueError(f"settings mismatch {k}")
                if pattern and a.get("map_resolution") != v.get("map_resolution"):
                    raise ValueError(f"wrong HDRI importance resolution {k}")
                for i, folder in enumerate((dest, out)):
                    sums[i].append(accept.rgb(folder, k, c))
            for film, images in zip(films, sums):
                film[f"{name}_{seed}"] = np.mean(images, axis=0)
        x, y = films
        if capture is not None:
            capture[name] = films
        if profile in ("product", "product6") and control is None:
            raise ValueError("product needs paired unclamped films")
        ao, bo = control[name] if control is not None else films
        # A black image lacks a denominator, including the unclamped pair.
        means = [accept.mean_img(film, name) for film in films]
        if any(im.mean() <= 0 for im in means) or (control is not None and any(
                accept.mean_img(x, name).mean() <= 0 for x in (ao, bo))):
            score = dict(case=name, passed=False, spatial_passed=False, invalid="black",
                         neo=means[0].mean(), cycles=means[1].mean())
        else:
            score = accept.compare_pair(profile, name, {f"{name}_{SEEDS[0]}":v}, x, y, ao, bo)
        score.update(index=v["index"], family=v["family"], units=v["units"],
                     node=v["objects"].get("hero", {}).get("node", "-"),
                     lamps=[l["kind"]["type"] for l in v["lights"]],
                     negatives=[sum(int((a<0).sum()) for a in f.values()) for f in films],
                     isolated=[accept.isolated(im) for im in means])
        result[name] = score
    if save:
        (dest/"scores.json").write_text(json.dumps(result, allow_nan=False, indent=1))
    return result


def campaign(args):
    for start in range(args.start, args.start+args.count, args.batch):
        out = args.out/f"shard-{start:06}"
        if (out/"done").exists():
            if json.loads((out/"done").read_text()) != vars_for_replay(args):
                raise ValueError("resume options changed")
            continue
        if shutil.disk_usage(AUDIT).free < 800_000_000:
            raise RuntimeError("low disk")
        recipes = {}
        for i in range(start, min(start+args.batch, args.start+args.count)):
            family = FAMILIES[i%len(FAMILIES)] if args.stress else None
            v = generate(i, args.seed, "studio" if args.studio else family, args.minimal)
            if any(o.get('node') == 'sss' for o in v['objects'].values()) and not args.sss:
                continue
            recipes[f"r{i}"] = dict(v, w=args.width, h=args.width, spp=args.spp, map_resolution=64)
        if not recipes:
            continue
        prepare(out, recipes)
        run(out, args.probes, cycles_bsdf=args.cycles_bsdf)
        # Canonicalize any tuples via the frozen recipes before scoring.
        for b in args.probes:
            scores = collect(out, json.loads((out/"recipes.json").read_text()), b, cycles_bsdf=args.cycles_bsdf)
            print(out, b, len(scores), "energy", sum(r["passed"] for r in scores.values()),
                  "spatial", sum(r["spatial_passed"] for r in scores.values()), flush=True)
        (out/"done").write_text(json.dumps(vars_for_replay(args)))
    if not args.screen_only and (args.width, args.spp) == (16, 64):
        from resample import follow_up
        for b in args.probes:
            follow_up(args.out, args.out/"adjudicated"/b, b, args.batch, cycles_bsdf=args.cycles_bsdf)


def vars_for_replay(args):
    return dict(vars(args), out=str(args.out), binaries={b:digest(AUDIT/b) for b in args.probes},
                scripts={f.name:digest(f) for f in (HERE/"scenes.py", HERE/"reference.py", HERE/"paired.py")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--seed", type=int, default=61743)
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--batch", type=int, default=160)
    parser.add_argument("--width", type=int, default=20)
    parser.add_argument("--spp", type=int, default=64)
    draw = parser.add_mutually_exclusive_group()
    draw.add_argument("--stress", action="store_true")
    draw.add_argument("--studio", action="store_true", help="Only unconstrained material / light combinations")
    parser.add_argument("--minimal", action="store_true")
    parser.add_argument("--sss", action="store_true")
    parser.add_argument("--cycles-bsdf", action="store_true",
                        help="Directional Cycles BSDF, retaining the reference integrator limits")
    parser.add_argument("--screen-only", action="store_true",
                        help="Skip automatic 1024-spp follow-up of failed 16x16, 64-spp screens")
    parser.add_argument("--probes", nargs="+", default=["before"])
    campaign(parser.parse_args())

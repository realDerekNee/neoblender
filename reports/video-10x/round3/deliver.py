"""Run one local job. Never import a view or movie from another measurement."""

import argparse
import hashlib
import json
import os
import subprocess as sp
import time

import numpy as np

from base import old, out, tmp
from segments import quality_check

now = time.perf_counter
driver = tmp / "experiment"
W, H = 1920, 1080


def sha(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inputs(scene):
    return [out / "duo.nb"] if scene == "duo" else sorted((old / scene).glob("*"))


def signature(scene, start, n, settings, spp):
    h = hashlib.sha256()
    h.update(json.dumps([scene, start, n, settings, spp, W, H], sort_keys=True).encode())
    for f in [driver, *inputs(scene)]:
        if f.is_file():
            h.update(f.name.encode())
            h.update(sha(f).encode())
    return h.hexdigest()


def settings(scene, variant):
    opts = dict(AA=4)
    extent, block = 240, 60
    if scene == "monster":
        spp, k = 64, 12
        opts.update(SCALE=1.30, POOL=1, EDGE=1)
        if variant == "raw":
            opts.pop("EDGE")
    elif scene == "duo":
        spp, k, extent, block = 14, 6, 60, 30
        opts.update(
            SCALE=1.28, LOCK=1, MOVER="actor,70,32,96,216,9;teal,54,32,72,170,8", PATCH="576,288,784,304,10"
        )
        if variant == "local":
            opts.pop("PATCH")
    elif scene == "classroom":
        spp, k, extent, block = 32, 5, 60, 30
        opts.update(SCALE=1.30, LAYERED=1, LOCK=1, POOL=1, EDGE=1, MIRROR="0.735,0.825,0.99,1")
        if variant == "plain":
            opts.pop("MIRROR")
    else:
        raise ValueError(scene)
    return spp, k, extent, block, opts


def spikes(path, count):
    # A local broken tile can hide behind a small global mean. A pixel
    # must change strongly in both directions around the suspect frame.
    # Only for this continuous studio shot (fast motion, but no cuts).
    data = sp.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
            "-threads",
            "2",
            "-i",
            path,
            "-vf",
            "scale=480:270",
            "-pix_fmt",
            "gray",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    y = np.frombuffer(data, "uint8").astype("f").reshape(count, 270, 480)
    d = (y[1:-1] - y[:-2]) * (y[1:-1] - y[2:])
    return {i + 1: int(a) for i, a in enumerate((d > 12**2).sum((1, 2))) if a > 0.006 * 480 * 270}


def transition_frames(y):
    """Same thresholds as production/segments.py; return suspect global frame indices."""
    d = np.abs(np.diff(y.astype("f"), axis=0)).mean(axis=1)
    usual = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(d, (4, 4), mode="reflect"), 9), axis=1)
    suspect = (d <= 0.06) | (d >= np.maximum(2.0 * usual, 1.5))
    bad = set()
    for j in np.flatnonzero(suspect):
        # A pair of jumps straddles a single wrong frame. A lone jump
        # leaves both neighbours ambiguous (they may share a segment).
        if j + 1 < len(d) and suspect[j + 1]:
            bad.add(int(j + 1))
        elif not j or not suspect[j - 1]:
            bad.update([int(j), int(j + 1)])
    return bad


def failed_frames(path, scene):
    if check(path, 240):
        return set(spikes(path, 240)) if scene == "duo" else set()
    # The segments were individually valid. A failed concatenation with
    # the wrong number of frames is an encoding/IO error, not a tile.
    raw = sp.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
            "-i",
            path,
            "-vf",
            "scale=320:180",
            "-pix_fmt",
            "gray",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    if len(raw) != 240 * 320 * 180:
        raise RuntimeError("concatenated frame count mismatch")
    suspect = transition_frames(np.frombuffer(raw, "uint8").reshape(240, -1))
    if not suspect:
        raise RuntimeError("cannot isolate an invalid transition")
    return suspect


def check(path, count):
    try:
        return path.exists() and quality_check(path, count)
    except sp.CalledProcessError:
        return False


def part(folder, scene, start, n, first, count, spp, params, content, attempt):
    name = f"f{first:03}-{attempt}"
    path = folder / (name + ".mp4")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("NB_", "HB_", "NEOBLENDER_"))}
    env["NB_CACHE_DIR"] = str(tmp / "cache")
    store = folder / f"views-{start:03}"
    opts = dict(params, SPAN=f"{first - start},{count}", CONTENT=content, STORE=store)
    env.update({("NB_ANIM_SHOT_" + k if k else "NB_ANIM_SHOT"): str(v) for k, v in opts.items()})
    cmd = [driver, old / scene, str(W), str(H), str(spp), "video", str(start), str(n), path]
    print(time.strftime("%T"), folder.name, name, "start", flush=True)
    t = now()
    with (folder / (name + ".log")).open("w") as f:
        proc = sp.run(cmd, env=env, text=True, stdout=sp.PIPE, stderr=f)
    wall = now() - t
    lines = (folder / (name + ".log")).read_text().splitlines()
    errors = [
        line
        for line in lines
        if any(s in line.lower() for s in ("failed", "fallback", "hang", "error", "panic"))
    ]
    facts = dict(
        file=path.name,
        frame=first,
        count=count,
        attempt=attempt,
        seconds=wall,
        exit=proc.returncode,
        message=" ".join(errors[-2:])[:300],
        saved=len(list(store.glob("*.hdr32"))),
    )
    if not proc.returncode:
        try:
            facts.update(json.loads(proc.stdout))
        except (ValueError, TypeError):
            errors.append("missing renderer statistics")
            facts["message"] = errors[-1]
        for line in lines:
            if line.startswith("shot "):
                facts.update(json.loads(line[5:]))
        if (
            facts.get("anchors") != params[""]
            or facts.get("frames") != count
            or (scene == "duo" and (facts.get("patch_pixels", 0) <= 0 or facts.get("moved_tris", 0) <= 0))
        ):
            errors.append("inconsistent renderer statistics")
            facts["message"] = errors[-1]
    facts["valid"] = bool(not proc.returncode and not errors and check(path, count))
    facts["content"] = content
    if facts["valid"] and scene == "duo" and count >= 3:
        bad = spikes(path, count)
        if bad:
            facts["valid"] = False
            facts["message"] = "local temporal impulse " + str(bad)
    if facts["valid"]:
        facts["sha256"] = sha(path)
    facts["including_check"] = now() - t
    return facts


def join(folder, rows):
    listing = folder / "parts.txt"
    listing.write_text("".join("file '%s'\n" % row["file"] for row in rows))
    dest = folder / "movie.mp4"
    sp.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            listing,
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            dest,
        ],
        check=True,
    )
    return dest


def deliver(scene, name, variant="v3", exercise=None, overrides=None, resume=False):
    t = now()
    if not name or name in (".", "..") or os.path.basename(name) != name or (tmp / name).is_symlink():
        raise ValueError("use a new job name in the experiment directory")
    folder = tmp / name
    folder.mkdir(exist_ok=resume)
    spp, k, extent, block, params = settings(scene, variant)
    params[""] = k
    if overrides:
        overrides = overrides.copy()
        spp = int(overrides.pop("spp", spp))
        extent = int(overrides.pop("extent", extent))
        block = int(overrides.pop("block", block))
        params.update(overrides)
        params = {k: v for k, v in params.items() if v is not None}
    if not (2 <= block <= extent <= 240 and not 240 % extent and not extent % block):
        raise ValueError("use complete spans of at least two frames")
    if exercise is not None and not (0 <= exercise < 240 and exercise % block == 0):
        raise ValueError("reject a segment by its first frame")
    plan = dict(
        scene=scene,
        variant=variant,
        spp=spp,
        extent=extent,
        block=block,
        params=params,
        exercise=exercise,
    )
    manifest = folder / "settings.json"
    history = folder / "trials.jsonl"
    rows = []
    previous_time = 0.0
    if resume:
        if plan != json.loads(manifest.read_text()):
            raise ValueError("resume settings mismatch")
        if history.exists():
            rows = [json.loads(line) for line in history.read_text().splitlines()]
        if rows:
            previous_time = rows[-1]["elapsed"]
            prior_result = folder / "result.json"
            if prior_result.exists():
                previous_time = max(previous_time, json.loads(prior_result.read_text())["wall"])
            if any(r.get("injected") for r in rows):
                exercise = None
    else:
        manifest.write_text(json.dumps(plan, indent=2))
    accepted = []
    for start in range(0, 240, extent):
        content = signature(scene, start, extent, params, spp)
        spans = range(start, start + extent, block)
        for first in spans:
            count = block
            prior = [r for r in rows if r["frame"] == first]
            if prior and any(r["content"] != content for r in prior):
                raise ValueError("inputs changed")
            if prior and prior[-1]["valid"]:
                candidate = folder / prior[-1]["file"]
                if (
                    candidate.exists()
                    and sha(candidate) == prior[-1]["sha256"]
                    and check(candidate, count)
                    and (scene != "duo" or not spikes(candidate, count))
                ):
                    accepted.append(prior[-1])
                    continue
            for attempt in range(len(prior), len(prior) + 6):
                row = part(folder, scene, start, extent, first, count, spp, params, content, attempt)
                if exercise == first and row["valid"]:
                    exercise = None
                    row["injected"] = True
                    row["valid"] = False
                    row["message"] = "simulated rejection after successful decode"
                row["elapsed"] = previous_time + (now() - t)
                rows.append(row)
                with (folder / "trials.jsonl").open("a") as log:
                    print(json.dumps(row), file=log, flush=True)
                print(
                    time.strftime("%T"),
                    row["file"],
                    row["valid"],
                    round(row["including_check"], 3),
                    row.get("reused"),
                    row["message"],
                    flush=True,
                )
                if row["valid"]:
                    accepted.append(row)
                    break
            else:
                raise RuntimeError(f"no accepted output at {first}")
    # Check across block boundaries, too. Retry the owning block,
    # reusing the exact same immutable job and its completed views.
    for cycle in range(7):
        dest = join(folder, accepted)
        bad = sorted(failed_frames(dest, scene))
        if not bad:
            break
        if cycle == 6:
            raise RuntimeError(f"repeated boundary failures {bad}")
        for slot in sorted({i // block for i in bad}):
            first = slot * block
            start = first // extent * extent
            content = accepted[slot]["content"]
            for _ in range(6):
                attempt = sum(r["frame"] == first for r in rows)
                row = part(folder, scene, start, extent, first, block, spp, params, content, attempt)
                row["boundary"] = bad
                row["elapsed"] = previous_time + now() - t
                rows.append(row)
                with history.open("a") as log:
                    print(json.dumps(row), file=log, flush=True)
                if row["valid"]:
                    accepted[slot] = row
                    break
            else:
                raise RuntimeError("cannot recover boundary")
    accepted_files = {r["file"] for r in accepted}
    elapsed = previous_time + (now() - t)
    result = dict(
        **plan,
        wall=elapsed,
        render=sum(r["seconds"] for r in accepted),
        failed=sum(r["including_check"] for r in rows if r["file"] not in accepted_files),
        retries=len(rows) - len(accepted),
        views_stored=params[""] * (240 // extent),
        rechecks=sum(r.get("retraced", 0) for r in rows),
        views_built_in_accepted=sum(r.get("anchors", 0) - r.get("reused", 0) for r in accepted),
        hits=sum(r.get("reused", 0) for r in accepted),
        trace=sum(r["trace_ms"] for r in accepted) / 1e3,
        replay=sum(r["replay_gpu_ms"] for r in accepted) / 1e3,
        patch=sum(r["patch_ms"] for r in accepted) / 1e3,
        area=sum(r["patch_pixels"] for r in accepted) / (W * H * sum(r["count"] for r in accepted)),
        sha256=sha(dest),
    )
    (folder / "result.json").write_text(json.dumps(result, indent=2))
    print("done", name, result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scene", choices=["classroom", "monster", "duo"])
    parser.add_argument("name")
    parser.add_argument("--variant", default="v3")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--exercise", type=int)
    parser.add_argument("--overrides", type=json.loads)
    deliver(**vars(parser.parse_args()))

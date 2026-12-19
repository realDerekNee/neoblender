"""Cold exports. Do not open reference images or old movies during a render."""

from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess as sp
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "round3"))
from deliver import check, join, sha, failed_frames, spikes

here = Path(__file__).resolve().parent
root = here.parents[2]
tmp = root / ".experiment/r4"
clock = time.perf_counter
driver = tmp / "experiment"
block = 60
nominal_spp = 64
frames = (16, 103, 229)
budgets = ("auto", "surface", "reproject", "medium", "dense")
options = {"": "auto", "VERIFY": 1, "BATCH_PATHS": 870000, "LOCK": 1}


def folder_for(scene):
    if scene == "blind":
        return tmp / "blind"
    return root / ".experiment/r2" / scene


def key(scene):
    h = hashlib.sha256()
    files = [here.parent / "round3/duo.nb"] if scene == "duo" else sorted(folder_for(scene).glob("*"))
    for f in [driver, *files]:
        if f.is_file():
            h.update(f.name.encode())
            h.update(sha(f).encode())
    h.update(json.dumps([scene, nominal_spp, 240, 1920, 1080, options], sort_keys=True).encode())
    return h.hexdigest()


def freeze():
    def git(*args):
        return sp.check_output(["git", *args], cwd=root, text=True).strip()

    assert git("branch", "--show-current") == "explore/video-10x"
    assert not git("status", "--porcelain", "--", "crates", str(here / "capture.py"))
    return dict(
        commit=git("rev-parse", "HEAD"),
        binary=sha(driver),
        capture=sha(Path(__file__)),
        options=options,
        block=block,
        held_out_input=key("blind"),
    )


def record(folder, row):
    with (folder / "attempts.jsonl").open("a") as f:
        print(json.dumps(row), file=f)


def render(folder, scene, content, first, n, probe="auto", reject=False):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("NB_", "HB_", "NEOBLENDER_"))}
    params = dict(options, STORE=folder / "views", CONTENT=content, SPAN=f"{first},{n}")
    if probe != "auto":
        assert scene == "classroom" and n == 1
        params["PROBE"] = probe
    if reject:
        params["TEST_REJECT"] = "60,180"
    env["NB_CACHE_DIR"] = str(tmp / "cache")
    env.update({("NB_ANIM_SHOT_" + k if k else "NB_ANIM_SHOT"): str(v) for k, v in params.items()})
    attempt = len(list(folder.glob(f"{probe}-{first:03}-*.log")))
    stem = f"{probe}-{first:03}-{attempt}"
    path = folder / (stem + ".mp4")
    start = clock()
    args = [driver, folder_for(scene), "1920", "1080", str(nominal_spp), "video", "0", "240", path]
    print(time.strftime("%T"), scene, stem, "start", flush=True)
    with (folder / (stem + ".log")).open("w") as log:
        run = sp.run(args, cwd=root, env=env, stdout=sp.PIPE, stderr=log, text=True)
    lines = (folder / (stem + ".log")).read_text().splitlines()

    def records(prefix):
        return [json.loads(line[len(prefix) :]) for line in lines if line.startswith(prefix)]

    row = dict(
        first=first,
        n=n,
        probe=probe,
        file=path.name,
        content=content,
        process=clock() - start,
        exit=run.returncode,
        saved=len(list((folder / "views").glob("*.hdr32"))),
        recovered=records("recovered "),
        surveys=records("survey "),
    )
    errors = [
        s
        for s in lines
        if not s.startswith(("shot ", "recovered ", "survey "))
        and any(
            t in s.lower()
            for t in [
                "render failed",
                "fallback",
                "gpu hang error",
                "panicked",
                "incomplete shot",
                "metal error",
            ]
        )
    ]
    if not run.returncode and records("shot "):
        row.update(json.loads(run.stdout))
        row.update(records("shot ")[-1])
        if row["frames"] != n or len(row["surveys"]) != n or not row["anchors"]:
            errors.append("invalid frame or survey count")
        if scene == "duo" and not row["moved_tris"]:
            errors.append("no geometry update")
    else:
        errors.append("renderer stopped")
    if not errors:
        if n == 1:
            fm = sp.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=nb_frames",
                    "-of",
                    "csv=p=0",
                    path,
                ],
                text=True,
            )
            if int(fm) != 1:
                errors.append("bad probe")
        elif not check(path, n):
            errors.append("invalid gray transitions")
        elif scene == "duo" and (issue := spikes(path, n)):
            errors.append("impulse " + str(issue))
    if path.is_file():
        row["sha256"] = sha(path)
    row.update(errors=errors, clock=clock() - start)
    print(
        time.strftime("%T"),
        stem,
        round(row["clock"], 3),
        row.get("reused"),
        len(row["recovered"]),
        errors,
        flush=True,
    )
    record(folder, row)
    return row


def single(folder, scene, content, f, n, probe="auto", exercise=False):
    for i in range(6):
        row = render(folder, scene, content, f, n, probe, reject=exercise and i == 0)
        if not row["errors"]:
            return row
    raise RuntimeError(f"cannot recover F{f:03}")


def run(scene, tag):
    t0 = clock()
    assert Path(tag).name == tag and tag not in ("", ".", "..")
    job = tmp / tag
    job.mkdir()
    content = key(scene)
    if scene == "classroom":
        # Every output is a requested single camera pose. Source views are shared
        # between sensitivity trials and charged once per projected delivery.
        for budget in budgets:
            for f in frames:
                single(job, scene, content, f, 1, budget)
        return
    if scene == "blind":
        assert tag == "blind-film"
        saved = json.loads((here / "freeze.json").read_text())
        assert freeze() == saved, "candidate changed since freeze"
    rows = [single(job, scene, content, f, block, exercise=scene == "duo") for f in range(0, 240, block)]
    seams = []
    for _ in range(6):
        dest = join(job, rows)
        bad = sorted(failed_frames(dest, scene))
        if not bad:
            break
        seams.append(bad)
        for idx in sorted({f // block for f in bad}):
            rows[idx] = single(job, scene, content, idx * block, block)
    else:
        raise RuntimeError("invalid concatenation")
    final = dict(
        scene=scene,
        settings=options,
        sha256=sha(dest),
        content=content,
        segments=[r["file"] for r in rows],
        seams=seams,
        wall=clock() - t0,
    )
    (job / "result.json").write_text(json.dumps(final, indent=2) + "\n")
    print(time.strftime("%T"), tag, final["wall"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("scene", choices=["classroom", "duo", "monster", "blind", "freeze"])
    cli.add_argument("tag", nargs="?")
    args = cli.parse_args()
    if args.scene == "freeze":
        with (here / "freeze.json").open("x") as f:
            print(json.dumps(freeze(), indent=2), file=f)
    else:
        run(args.scene, args.tag or args.scene + "-film")

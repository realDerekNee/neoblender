"""Frozen blind exports. Each shot starts with an empty cache. No image scoring here."""

from pathlib import Path
from time import perf_counter
import sys
import subprocess as sp
import json
import os
import shutil
from hashlib import sha256

p = Path(__file__).resolve().parent
root = p.parents[2]
r = root / ".experiment/r9"
sys.path[:0] = [str(p.parent / k) for k in ("round8", "production")]
import deliver8 as delivery  # noqa: E402
import segments  # noqa: E402
import series  # noqa: E402
import time_run  # noqa: E402
from deliver8 import digest, bytes_per  # noqa: E402

delivery.here = p
series.tmp = segments.tmp = time_run.tmp = r


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False) + "\n")


def inputs(scene):
    expected = json.loads((p / "inputs.json").read_text())[scene]["inputs"]
    assert {k: digest(r / scene / k) for k in expected} == expected
    return expected


def freeze():
    def git(*args):
        return sp.check_output(["git", *args], cwd=root, text=True).strip()

    assert git("branch", "--show-current") == "explore/video-10x"
    assert not git("status", "--porcelain", "--", "crates", str(p))
    assert not (p / "freeze.json").exists()
    save(
        p / "freeze.json",
        dict(
            commit=git("rev-parse", "HEAD"),
            stock=digest(r / "original"),
            binary=digest(r / "blind-engine"),
            driver=digest(Path(__file__)),
            inputs=digest(p / "inputs.json"),
            plan=digest(p / "PLAN.md"),
        ),
    )


def controls(scene):
    inputs(scene)
    info = json.loads((p / "freeze.json").read_text())
    assert digest(r / "original") == info["stock"]
    dest = p / (scene + "-64.mp4")
    if not dest.exists():
        start = perf_counter()
        segments.export(scene, "fine64", 64, 20, "fine")
        wall = perf_counter() - start
        rec = json.loads((r / (scene + "-fine64.json")).read_text())
        rec.update(wall=wall, program=info["stock"])
        shutil.copyfile(r / (scene + "-fine64.mp4"), dest)
        assert rec["sha256"] == digest(dest)
        save(p / (scene + "-64.json"), rec)
    series.reference(scene, series.pairs + series.holdout)
    (p / (scene + "-stock.jsonl")).write_text(
        "".join(
            line + "\n"
            for line in (r / "timing.jsonl").read_text().splitlines()
            if json.loads(line)["scene"] == scene
        )
    )


def candidate(scene):
    start = perf_counter()
    files = inputs(scene)
    binary = r / "blind-engine"
    info = json.loads((p / "freeze.json").read_text())
    assert info["binary"] == digest(binary) and info["inputs"] == digest(p / "inputs.json")
    auth = sha256((info["binary"] + json.dumps(files, sort_keys=True)).encode()).hexdigest()
    directory = r / ("video-" + scene)
    directory.mkdir()
    record = dict(scene=scene, tag=scene, program=info["binary"], content=auth, attempts=[], parts=[])
    chunks = []
    for a in range(32):
        cursor = len(chunks)
        raw = directory / f"attempt-{a}.rgba"
        stderr = raw.with_suffix(".log")
        env = {k: v for k, v in os.environ.items() if not k.startswith(("NB_", "NEOBLENDER_", "HB_"))}
        env.update(
            NB_CACHE_DIR=str(r / "cache"),
            NB_ANIM_SHOT="auto",
            NB_ANIM_SHOT_VERIFY="1",
            NB_ANIM_SHOT_BATCH_PATHS="870000",
            NB_ANIM_SHOT_LOCK="1",
            NB_ANIM_SHOT_STORE=str(directory / "views"),
            NB_ANIM_SHOT_CONTENT=auth,
            NB_ANIM_SHOT_SPAN=f"{cursor},{240 - cursor}",
            NB_ANIM_TRANSPORT_TIMINGS="1",
        )
        t = perf_counter()
        print(scene, "auto", a, cursor, flush=True)
        with stderr.open("w") as err:
            run = sp.run(
                [binary, r / scene, "1920", "1080", "4", "automatic", "0", "240", raw],
                stderr=err,
                stdout=sp.PIPE,
                env=env,
                text=True,
            )
        dt = perf_counter() - t
        lines = stderr.read_text().splitlines()

        def read(key):
            return [json.loads(x[len(key) + 1 :]) for x in lines if x.startswith(key + " ")]

        errors = [
            x[:450]
            for x in lines
            if any(y in x.lower() for y in ("error", "panic", "failed", "fallback", "hang", "incomplete"))
        ]
        frames = raw.stat().st_size // bytes_per if raw.exists() else 0
        row = dict(
            index=a,
            first=cursor,
            wall=dt,
            code=run.returncode,
            frames=frames,
            selection=read("selection"),
            stats=read("transport") + read("shot"),
            ticks=read("path_tick"),
            recovered=read("recovered"),
            surveys=read("survey"),
            errors=errors,
        )
        record["attempts"].append(row)
        save(directory / "partial.json", record)
        print(scene, round(dt, 3), frames, row["selection"], errors[:2], flush=True)
        if not run.returncode:
            assert json.loads(run.stdout)["frames"] == frames == 240 - cursor and len(row["stats"]) == 1
            assert raw.stat().st_size == bytes_per * frames
        elif not any(
            any(
                s in line.lower()
                for s in (
                    "kiogpu",
                    "command buffer",
                    "incomplete shot",
                    "gpu hang",
                    "metal error",
                    "gpu submission",
                )
            )
            for line in lines
        ):
            raise RuntimeError(stderr)
        good = frames - int(run.returncode != 0 and cursor + frames == 240)
        chunks.extend((raw, i) for i in range(good))
        if len(chunks) == 240:
            break
    record["trace_wall"] = perf_counter() - start
    assert len(chunks) == 240
    tiers = {q["tier"] for a in record["attempts"] for q in a["selection"]}
    assert len(tiers) == 1
    record["variant"] = tiers.pop()
    delivery.finish(record, directory, chunks, p / (scene + ".mp4"), start)


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        freeze()
    else:
        assert sys.argv[1] in ("candidate", "controls")
        for scene in sys.argv[2:]:
            assert scene in ("pavilion", "washer", "traffic")
            (candidate if sys.argv[1] == "candidate" else controls)(scene)

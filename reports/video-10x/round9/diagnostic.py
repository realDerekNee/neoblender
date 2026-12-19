"""Retain the rejected blind outputs for diagnosis. This never upgrades a rejected shot."""

from run9 import r, p, save, delivery, digest, segments, series
import time
import json
import sys
import shutil


def diagnostic_video(scene):
    folder = r / ("video-" + scene)
    rec = json.loads((folder / "partial.json").read_text())
    assert (folder / "000.mp4").is_file() and not (p / (scene + ".mp4")).exists()
    assert not delivery.validate(folder / "000.mp4", 20)
    init = (r / f"candidate-{scene}.log").stat()
    rec["trace_wall"] = sum(a["wall"] for a in rec["attempts"])
    rec["variant"] = rec["attempts"][-1]["selection"][0]["tier"]
    rec["first_attempt"] = max(rec["trace_wall"], init.st_mtime - init.st_birthtime)
    rec["diagnostic"] = True
    rec["continuity_failures"] = []
    chunks = [
        (folder / f"attempt-{a['index']}.rgba", k) for a in rec["attempts"] for k in range(a["frames"])
    ]
    assert len(chunks) == 240
    old = delivery.validate

    def observe(path, count):
        if not old(path, count):
            rec["continuity_failures"].append(path.name)
        # Write the rejected file as evidence; do not suppress its failure in scoring.
        return True

    delivery.validate = observe
    dst = folder / "diagnostic"
    dst.mkdir()
    start = time.perf_counter()
    delivery.finish(rec, dst, chunks, p / (scene + ".mp4"), start - rec["first_attempt"])
    rec["elapsed_with_pause"] = time.time() - init.st_birthtime
    save(p / (scene + "-video.json"), rec)
    print(rec["continuity_failures"], rec["elapsed_with_pause"])


def diagnostic_stock(scene):
    # Valid, noncrashing renders can have discontinuities in the shot itself.
    # Keep the earliest decodable original. Never choose the most similar one.
    jobs = [
        x
        for x in map(json.loads, (r / "timing.jsonl").read_text().splitlines())
        if x["scene"] == scene and x["mode"] == "fine"
    ]
    initial = (r / f"controls-{scene}.log").stat()
    assert not (p / (scene + "-64.mp4")).exists()
    assert not (r / (scene + "-fine64.json")).exists()
    start = time.perf_counter()
    first = next(x for x in jobs if not x["code"] and not x["errors"] and x["start"] == 0)
    assert not segments.quality_check(r / f"{scene}-{first['key']}.mp4", 20)
    save(r / (scene + "-fine64-000.json"), first)
    failed = []
    valid = segments.quality_check

    def observe(path, count):
        if not valid(path, count):
            failed.append(path.name)
        return True

    segments.quality_check = observe
    segments.export(scene, "fine64", 64, 20, "fine")
    rec = json.loads((r / f"{scene}-fine64.json").read_text())
    rec.update(
        diagnostic=True,
        continuity_failures=failed,
        rejected=[x["key"] for x in jobs if x["key"] not in rec["chunks"]] + rec["rejected"],
        program=digest(r / "original"),
        wall=time.perf_counter() - start + initial.st_mtime - initial.st_birthtime,
        elapsed_with_pause=time.time() - initial.st_birthtime,
    )
    shutil.copyfile(r / (scene + "-fine64.mp4"), p / (scene + "-64.mp4"))
    save(p / (scene + "-64.json"), rec)
    series.reference(scene, series.pairs + series.holdout)
    (p / (scene + "-stock.jsonl")).write_text(
        "".join(
            line + "\n"
            for line in (r / "timing.jsonl").read_text().splitlines()
            if json.loads(line)["scene"] == scene
        )
    )


if __name__ == "__main__":
    assert sys.argv[1] in ("candidate", "controls")
    (diagnostic_video if sys.argv[1] == "candidate" else diagnostic_stock)(sys.argv[2])

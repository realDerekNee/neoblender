"""Verify the public archive, including frame provenance across restarts. Never invokes Metal."""

import json
from pathlib import Path
import subprocess as sp
import sys
from hashlib import sha256
import csv

p = Path(__file__).resolve().parent


def read(name):
    with (p / name).open() as f:
        return list(csv.DictReader(f))


def verify_times(tag, gate):
    log = json.loads((p / f"{tag}-video.json").read_text())
    assert log["tag"] == tag and log["scene"] == "blind"
    config = tag.partition("_")[0]
    (trial,) = [v for v in read(gate) if v["scene"] == "blind" and v["tag"] == config]
    assert trial["passed"] == "True" and float(trial["speed"]) >= 5
    if tag != "offset21":
        assert all(
            v["program"] == log["program"] and f"{v['radius']},{v['variant']}" == log["variant"]
            for v in map(json.loads, (p / (config + ".jsonl")).read_text().splitlines())
            if v["scene"] == "blind"
        )
    attempts = log["attempts"]
    assert not attempts[-1]["code"] and all(a["code"] for a in attempts[:-1])
    assert sum(a["wall"] for a in attempts) <= log["trace_wall"]
    assert [v["start"] for v in log["parts"]] == list(range(0, 240, 20))
    assert sum(v["seconds"] for v in log["parts"]) + log["trace_wall"] <= log["wall"]
    index = {f"attempt-{j}.rgba": a for j, a in enumerate(attempts)}
    for part in log["parts"]:
        frames = part.get("inputs", [(part["raw"], part["offset"] + i) for i in range(20)])
        assert len(frames) == 20
        for i, (name, offset) in enumerate(frames):
            a = index[name]
            assert 0 <= offset < a["frames"] and a["first"] + offset == part["start"] + i
    final = attempts[-1]
    (e,) = final["stats"]
    assert [o["frame"] for o in e["outputs"]] == list(range(final["first"], 240))
    assert e["start"] == max(0, final["first"] - e["radius"])
    assert len(e["bins"]) == len(e["path_seconds"]) == 240 - e["start"]
    if "secondary_bytes" in e:
        assert len(e["secondary_bytes"]) == 21
        assert sum(e["secondary_bytes"]) + e["primary_bytes"] == e["packet_bytes"]
    assert all(v["passed"] == "True" for v in read(tag + "-quality.csv"))


def run(*args):
    sp.run([sys.executable, p / args[0], *args[1:], "--verify"], check=True)


def review(name, frames):
    movie = p / name
    (stream,) = json.loads(
        sp.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams", "-of", "json", movie]
        )
    )["streams"]
    assert (stream["width"], stream["height"], stream["r_frame_rate"], stream["nb_frames"]) == (
        1920,
        1080,
        "24/1",
        str(frames),
    )
    sp.run(["ffmpeg", "-v", "error", "-xerror", "-i", movie, "-f", "null", "-"], check=True)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Disable -O for this audit")
    for line in (p / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        assert sha256((p / name).read_bytes()).hexdigest() == digest, name
    run("gate7.py")
    run("score7.py")
    for variant in ("cut21", "tangent21"):
        run("audit_area.py", variant)
    run("classroom.py")
    for tag, file in (("offset21", "gate.csv"), ("fast21", "ship-gate.csv"), ("budget21", "cap-gate.csv")):
        verify_times(tag, file)
        run("ship.py", tag)
    for name in ("budget21_b", "budget21_c"):
        verify_times(name, "cap-gate.csv")
        run("ship.py", name)
    run("motion7.py")
    for video, count in (("comparison.mp4", 240), ("slow.mp4", 288), ("classroom.mp4", 240)):
        review(video, count)
    print("Round 7 archive verified")

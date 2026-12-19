"""Recreate the overview tables, check the frozen routing inputs and decode all review reels."""

import json
import subprocess as sp
import sys
from grade9 import cases, p, table, read, digest, save


def summary(name, rows):
    dest = p / f"{name}.csv"
    if sys.argv[1:] == ["--write"]:
        save(dest, rows)
    else:
        assert list(table(dest)) == rows
    print(name, len(rows))


def check_reels():
    targets = [s + "-comparison" for s in (*cases, "flight", "burst4")] + ["edges-slow", "flight-recovery"]
    for stem in targets:
        path = p / f"{stem}.mp4"
        (v,) = json.loads(
            sp.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-count_frames",
                    "-show_entries",
                    "stream=width,height,codec_name,r_frame_rate,nb_read_frames,pix_fmt",
                    "-of",
                    "json",
                    path,
                ]
            )
        )["streams"]
        print(stem, v)
        assert (
            v["width"],
            v["height"],
            v["nb_read_frames"],
            v["r_frame_rate"],
            v["codec_name"],
            v["pix_fmt"],
        ) == (1920, 1080, "240", "24/1", "h264", "yuv420p")
        sp.run(["ffmpeg", "-v", "error", "-xerror", "-i", path, "-f", "null", "-"], check=True)


def audit():
    lock = read("freeze.json")
    for key, file in (("driver", "run9.py"), ("plan", "PLAN.md"), ("inputs", "inputs.json")):
        assert digest(p / file) == lock[key]
    for shot in cases:
        assert read(shot + "-video.json")["program"] == lock["binary"]
    summary("blind", [table(p / (shot + "-result.csv"))[0] for shot in cases])
    gates = []
    order = ["pivot", "long", "rate", "compact", "sprint", "queue", "burst"]
    for path in p.glob("*-gate.csv"):
        (row,) = table(path)
        attempts = list(map(json.loads, (p / (row["tag"] + ".jsonl")).read_text().splitlines()))
        first = attempts[0]
        params = {k: str(first[k]) for k in ("variant", "radius", "program")}
        assert all(all(str(a[k]) == v for k, v in params.items()) for a in attempts)
        gates.append({**row, **params, "retries": str(len(attempts) - 2)})

    def index(row):
        tag = row["tag"]
        family = next((i for i, s in enumerate(order) if tag.startswith(s)), len(order))
        return family, tag

    summary("probes", sorted(gates, key=index))
    rows = []
    for path in p.glob("*-timing.csv"):
        (entry,) = table(path)
        tag = entry["tag"]
        movie = read(tag + "-video.json")
        (gate,) = [a for a in gates if a["tag"] == tag]
        assert movie["program"] == gate["program"] and gate["passed"] == "True"
        assert digest(p / (tag + ".mp4")) == movie["sha256"]
        stop = movie["trace_wall"]
        assert len(movie["parts"]) == 12
        last = 0
        for part in movie["parts"]:
            start, end = part["begin"], part["end"]
            assert last <= start < end <= movie["wall"]
            assert abs(end - start - part["duration"]) < 1e-6
            assert abs(max(0, end - max(start, stop)) - part["seconds"]) < 1e-6
            last = end
        assert all(x["injected"] is False for x in movie["attempts"])
        rows.append(entry)
    summary("delivery", sorted(rows, key=index))
    assert {x["tag"] for x in rows} == {
        f.name.removesuffix("-video.json") for f in p.glob("*-video.json")
    } - set(cases)
    if sys.argv[1:] != ["--write"]:
        check_reels()


if __name__ == "__main__":
    assert sys.argv[1:] in ([], ["--write"])
    audit()

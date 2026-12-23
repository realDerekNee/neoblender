"""Validate fresh archive and independent restart logs. Profile data is separate."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from run import LIMIT, ROOT


def family(row, *, restored=False):
    if restored:
        from restart import require_restart

        require_restart(row)
    elif row["capture"].get("restored") or row["capture"]["atlas"]["hits"]:
        raise ValueError("expected a fresh scene export")
    render = row["render"]
    ar = render["archive"]
    names = ar["entries"]
    if (
        ar["fallback"]
        or ar["errors"]
        or not ar["bytes"]
        or not ar["key"]
        or not names
        or len(names) != len(set(names))
        or "trace_instanced" not in names
        or not 0 < ar["total_ms"] <= render["pipeline_ready_ms"] <= render["load_ms"]
        or not 0 < render["bvh_ready_ms"] <= render["load_ms"]
        or not 0 < row["footprint"] <= LIMIT
        or not 0 < row["compiler_inclusive_upper"] <= 27 << 30
        or render.get("timestamps")
        or render["replay"] is not None
        or not row["job"]["staged"]
        or row["post"]["requested"] != "project"
        or row["post"]["configured"] != row["post"]["project_device"]
        or not row["lock"]
    ):
        raise ValueError("incomplete pipeline evidence")
    return (
        ar["key"],
        names,
        ar["bytes"],
        row["sha256"],
        render["device"],
        render["effective_controls"],
        render["spp"],
        render["seed"],
        row["lock"],
    )


def compare(first, restart, *, restored=False):
    if family(first) != family(restart, restored=restored):
        raise ValueError("different pipeline family or project")
    times = []
    for row, status in zip([first, restart], ["empty", "hit"], strict=True):
        r = row["render"]
        a = r["archive"]
        c = row["capture"]
        if a["status"] != status or (a["write_ms"] > 0) != (status == "empty"):
            raise ValueError("expected new archive followed by strict hit")
        manifest = c.get("manifest_ms", c["layout_ms"])
        if not 0 < c["layout_ms"] <= manifest <= c["geometry_ms"] <= c["published_ms"]:
            raise ValueError("out-of-order publication")
        # CPU timestamps in each process are intervals. Align at graph
        # publication. A short polling delay is not deducted from the frame.
        end = c["layout_ms"] + r["pipeline_ready_ms"]
        start = end - a["total_ms"]
        overlap = max(0.0, min(end, c["published_ms"]) - start)
        times.append(
            {
                "status": status,
                "archive": a,
                "first_ms": row["first_ms"],
                "graph_ms": c["layout_ms"],
                "manifest_ms": manifest,
                "geometry_ms": c["geometry_ms"],
                "export_ms": c["published_ms"],
                "estimated_overlap_ms": overlap,
                "setup_ms": r["setup_ms"],
                "geometry_wait_ms": r["geometry_wait_ms"],
                "load_ms": r["load_ms"],
                "texture_ms": r["texture_ms"],
                "bvh_ready_from_graph_ms": r["bvh_ready_ms"],
                "pipeline_ready_from_graph_ms": r["pipeline_ready_ms"],
            }
        )
    return times


def diagnostic(split, replay):
    if (
        split["sha256"] != replay["sha256"]
        or split["effective_controls"] != replay["effective_controls"]
        or split["seed"] != replay["seed"]
        or replay["spp"] != 1
        or split["replay"] is not None
        or not replay["replay"]
        or len(split["ms"]) != 2
    ):
        raise ValueError("unmatched diagnostic runs")
    tally = defaultdict(float)
    seen = set()
    for frame, batch, phase, depth, name, ms in split["timestamps"]:
        if frame != 1:
            continue
        token = (batch, phase, depth, name)
        if token in seen or not ms >= 0:
            raise ValueError("duplicate or invalid timing")
        seen.add(token)
        tally[name + ("_" + str(depth) if name == "trace_shade" else "")] += ms
    if abs(sum(tally.values()) - split["trace_ms"][1]) > 0.01:
        raise ValueError("incomplete GPU intervals")
    r = replay["replay"]
    return {
        "spp": split["spp"],
        "batches": split["spp"] // split["sample_group"],
        "measured_gpu_ms": split["trace_ms"][1],
        "times_ms": tally,
        "wall_ms": split["ms"][1],
        "replay_segments": r["counts"][0],
        "separate_replay_ms": {
            k: median(v) for k, v in zip(r["stages"], r["ms"], strict=True)
        },
    }


def read(folder):
    return json.loads((folder / "result.json").read_text())


def compare_files(a, b, *, restored=False):
    if (a / "signature").read_bytes() != (b / "signature").read_bytes():
        raise ValueError("different executables")
    first, restart = read(a), read(b)
    timings = compare(first, restart, restored=restored)
    if restored:
        if (
            first["pid"] == restart["pid"]
            or restart["job"]["reuse_from"] != str(a.resolve())
            or not first["job"]["seal"]
            or not first["seal_ms"] > 0
        ):
            raise ValueError("not a fresh process reopening this export")
        digests = []
        for loc, record in ((a, first), (b, restart)):
            with (loc / "0.rgb").open("rb") as f:
                h = hashlib.file_digest(f, "sha256").hexdigest()
            if h != record["post"]["rows"][0]["sha"]:
                raise ValueError("damaged linear result")
            digests.append(h)
        if digests[0] != digests[1]:
            raise ValueError("restart differs from sealed render")
        timings[0]["seal_ms"] = first["seal_ms"]
        timings[1]["verify_ms"] = restart["capture"]["restored"]["verify_ms"]
        timings[1]["rgb_sha256"] = digests[0]
    return timings


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("prefix", type=Path, help="output JSON")
    ap.add_argument("first")
    ap.add_argument("restart")
    ap.add_argument("--scene", choices=("junk", "spring"))
    ap.add_argument(
        "--restored",
        action="store_true",
        help="require sealed inputs and byte-identical output",
    )
    ap.add_argument(
        "--profile", action="append", nargs=2, default=[], metavar=("SPLIT", "REPLAY")
    )
    args = ap.parse_args()
    result = {}
    for key in [args.scene] if args.scene else ("junk", "spring"):
        a, b = [ROOT / "cold" / tag / key for tag in (args.first, args.restart)]
        result[key] = compare_files(a, b, restored=args.restored)
    result["diagnostics"] = {
        split: diagnostic(
            read(ROOT / "r4" / split / "junk"), read(ROOT / "r4" / replay / "junk")
        )
        for split, replay in args.profile
    }
    args.prefix.write_text(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()

"""Check exact reproducibility of an instanced paired run, outside the timed path."""

import argparse
import hashlib
import json
import re
from pathlib import Path

from PIL import Image


def digest(path, expected):
    if path.stat().st_size != expected:
        raise ValueError(f"unexpected buffer size in {path}")
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(root, tag, key):
    if not re.fullmatch("[a-zA-Z0-9-]+", tag):
        raise ValueError("invalid trace tag")
    trace = root / tag / key
    post = root / ("c" + tag) / key
    render, compose = [
        json.loads((p / "result.json").read_text()) for p in (trace, post)
    ]
    rows = compose["rows"]
    if (
        render["sha256"] != compose["sha256"]
        or compose["args"]["source"] != tag
        or render["args"]["tag"] != tag
        or render["key"] != key
        or compose["key"] != key
        or len(rows) < 2
        or len(rows) != render["args"]["repeat"]
        or len(rows) != len(render["trace_ms"])
    ):
        raise ValueError("need matching trace and compose results with repeats")
    w, h = render["width"], render["height"]
    frames = []
    for i, row in enumerate(rows):
        # The native film stores combined, emission and AO as three float4s.
        film = digest(trace / f"{i}.film", w * h * 48)
        rgb = digest(post / f"{i}.rgb", w * h * 12)
        if rgb != row["sha"]:
            raise ValueError(f"linear output differs from the compositor log at {i}")
        with Image.open(post / f"{i}.png") as image:
            if image.size != (w, h):
                raise ValueError(f"unexpected PNG dimensions at {i}")
            # Ignore time stamps and other encoder metadata.
            png = hashlib.sha256(image.convert("RGBA").tobytes()).hexdigest()
        frames.append({"film": film, "linear": rgb, "png_pixels": png})
    return {
        "tag": tag,
        "scene": key,
        "seed": render["seed"],
        "spp": render["spp"],
        "frames": frames,
        "identical": all(row == frames[0] for row in frames[1:]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("keys", nargs="+", choices=("spring", "junk"))
    args = parser.parse_args()
    results = [check(Path("target/huge/r4"), args.tag, k) for k in args.keys]
    print(json.dumps(results, indent=2))
    raise SystemExit(0 if all(r["identical"] for r in results) else 1)

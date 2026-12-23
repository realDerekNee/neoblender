"""Read-only evidence for dispatch order and shared GPU rounds. No access to the lock."""

import argparse
import re
from datetime import datetime
from pathlib import Path

import numpy as np
from glass_round import out, read, root, sha
from PIL import Image
from score import csvfile


def leases(lines, start):
    current = None
    for line in lines:
        if line[:19] < start:
            continue
        m = re.fullmatch(
            r"(.{19})\s+(take|free)\s+nb-caustics\s+pid\s+(\d+)\s+"
            r"(?:等了|拿了)\s+(\S+)\s+nb-caustics serial batch (\d+).*",
            line.strip(),
        )
        if not m:
            continue
        ts, event, pid, duration, batch = m.groups()
        if event == "take":
            if current:
                raise ValueError("unmatched start for an earlier serial round")
            current = ts, pid, batch, duration
        else:
            if not current or current[1:3] != (pid, batch):
                raise ValueError("missing start for this serial round")
            taken, _, _, wait = current
            seconds = (datetime.fromisoformat(ts) - datetime.fromisoformat(taken)).total_seconds()
            if seconds < 0:
                raise ValueError("clock moved backwards")
            yield {
                "take_local": taken,
                "free_local": ts,
                "pid": pid,
                "round": batch,
                "fifo_wait": wait,
                "held": duration,
                "elapsed_sec_rounded": int(seconds),
            }
            current = None
    if current:
        raise ValueError("one round is still active")


def verify_order():
    def identity(row):
        return row["scene"], row["w"], row["tag"]

    records = {identity(r): r for r in read(root / "quality.csv")}
    profiles = {identity(r): r for r in read(root / "profile.csv")}
    for (name, w, tag), record in records.items():
        if not re.search(r"\.ord[48][.-]", tag):
            continue
        plain = re.sub(r"\.ord[48](?=[.-])", "", tag)
        if (name, w, plain) not in records:
            continue  # Require a pair using the exact same settings and build.
        previous = records[name, w, plain]
        a, b = profiles[name, w, plain], profiles[name, w, tag]
        assert a["sha256"] == b["sha256"] and a["sha256"]
        assert a["sample_count"] == b["sample_count"] and a["sample_count"]
        images = [out / row["png"] for row in (previous, record)]
        raw = [i.with_name("frame.aov") for i in images]
        with Image.open(images[0]) as ia, Image.open(images[1]) as ib:
            diff = np.abs(
                np.asarray(ia.convert("RGB"), dtype=np.int16) - np.asarray(ib.convert("RGB"), dtype=np.int16)
            )
        same = ""
        extra = {"raw_rgb_changed": "", "raw_rgb_max_abs": "", "albedo_changed": "", "normal_changed": ""}
        if any(p.exists() for p in raw):
            assert all(p.is_file() and p.stat().st_size > 0 for p in raw)
            same = sha(raw[0]) == sha(raw[1])
            shapes = [tuple(np.fromfile(p, dtype="<u4", count=2)) for p in raw]
            assert shapes[0] == shapes[1] == (int(w), int(w) * 9 // 16)
            c, d = [np.fromfile(p, dtype="<f4", offset=8).reshape(3, -1, 3) for p in raw]
            assert c.shape[1] == int(w) ** 2 * 9 // 16
            delta = np.abs(c - d)
            assert np.isfinite(delta).all()
            color, albedo, normal = np.any(delta > 0, axis=-1).sum(axis=1)
            extra.update(
                raw_rgb_changed=color,
                raw_rgb_max_abs=delta[0].max(),
                albedo_changed=albedo,
                normal_changed=normal,
            )
        yield {
            "scene": name,
            "width": w,
            "plain": plain,
            "ordered": tag,
            "samples": a["sample_count"],
            "changed_pixels": int((diff > 0).any(axis=-1).sum()),
            "max_8bit": int(diff.max()),
            "raw_bitwise_equal": same,
            **extra,
            "walk_ms_before": a["gpu_walk_ms"],
            "walk_ms_after": b["gpu_walk_ms"],
            "walk_ratio": round(float(a["gpu_walk_ms"]) / float(b["gpu_walk_ms"]), 4),
        }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", type=Path)
    ap.add_argument("--start", default="2026-12-19 18:46:04")
    args = ap.parse_args()
    if args.log:
        with args.log.open() as f:
            rounds = list(leases(f, args.start))
        csvfile(root / "queue.csv", rounds)
        print(len(rounds), "completed rounds")
    comparisons = list(verify_order())
    csvfile(root / "order.csv", comparisons)
    print(len(comparisons), "order comparisons")

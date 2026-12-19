"""Keep one shader change distinct from the later sampling search."""

import sys

from product_refine import trial
from product_score import compare, root
from products import scenes
from score import csvout, pixels, records

if __name__ == "__main__":
    action, fixed, roi = sys.argv[2:5]
    stage = "round24"
    d = root / stage
    labels = ["original", "early"]
    if action == "run":
        for idx, scene in enumerate(scenes):
            for name in labels if idx % 2 else labels[::-1]:
                trial(
                    stage, "v26" if name == "early" else "v25", scene, name, 12, 0, 144, int(roi), int(fixed)
                )
    else:
        compare(stage, {s: labels for s in scenes}, "终止路径的着色开销   /   同采样对照")
        table = []
        for s in scenes:
            a, b = [records(d / f"{s}_{tag}.jsonl")[0] for tag in labels]
            diff = abs(pixels(a["png"]) - pixels(b["png"]))
            table.append(
                {
                    "scene": s,
                    "control_trace": a["trace_ms"],
                    "test_trace": b["trace_ms"],
                    "speed": a["trace_ms"] / b["trace_ms"],
                    "changed_px": int((diff.max(-1) > 0).sum()),
                    "peak": round(diff.max() * 255),
                }
            )
        csvout(d / "parity.csv", table)

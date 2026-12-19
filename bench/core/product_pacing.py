"""Summarize completed GPU reference checks without publishing a retry time."""

import json
import re

import numpy as np
from product_score import Ref, dest, root
from score import csvout, pixels, records

counts = []
for n in (1024, 8192):
    key = dest / f"phone_dark_paced{n}"
    log = key.with_suffix(".log").read_text()
    last = log.split("clear / flock")[-1]
    if "DISCARD" in last or "Metal retry" in last:
        counts.append(
            {
                "spp": n,
                "device": "metal",
                "clean": False,
                "first_s": "",
                "checkpoints": "",
                "commands": "",
                "gaps": "",
                "max_ms": "",
                "psnr": "",
                "max_code": "",
                "changed_pixels": "",
            }
        )
        continue
    rec = records(key.with_suffix(".jsonl"))[0]
    assert (rec["w"], rec["h"], rec["device"], rec["spp"], rec["denoise"]) == (1280, 720, "metal", n, False)
    assert "backoff=true" not in last
    gaps = re.findall(r"trace idle gaps=(\d+) checkpoint=(\d+)", last)
    times = re.findall(r"commands n=(\d+).*?max=([.0-9]+)", last)
    assert len(gaps) == len(times) and gaps and int(gaps[0][1]) == 0
    ref = root / "round10" / "reference" / "phone_dark_8192spp.png"
    measured = Ref(ref).measure(rec["png"])
    diff = np.abs(pixels(ref) - pixels(rec["png"])) * 255
    counts.append(
        {
            "spp": n,
            "device": "metal",
            "clean": True,
            "first_s": round(rec["first_ms"] / 1000, 3),
            "checkpoints": len(gaps),
            "commands": sum(int(r[0]) for r in times),
            "gaps": sum(int(r[0]) for r in gaps),
            "max_ms": max(float(r[1]) for r in times),
            "psnr": measured["psnr"],
            "max_code": round(float(diff.max())),
            "changed_pixels": int(np.any(diff > 0, axis=-1).sum()),
        }
    )
csvout(dest / "pacing.csv", counts)
print(json.dumps(counts))

"""Rebuild the five fused speaker command indices without executing Metal.

Use the batch, strip size, automatic minimum and END-exclusive film bounds of
renderer-core 229325e, from metal_pt.rs, metal_still.rs and adaptive.rs.
"""

import csv
import math
import re
import sys
from pathlib import Path

TRACE = re.compile(
    r"Metal trace command (\d+) failed \((\d+)\) \[fused spp (\d+)\.\.(\d+) rows (\d+)\.\.(\d+)\]: (Caused GPU Hang|Impacting Interactivity)"
)


def locate(command, adaptive, serial):
    width, height = 1280, 720
    batch = 1 if serial else 2
    budget = 131072 if serial else 393216
    band = (budget // width // batch) // 8 * 8
    minimum = math.ceil(16 / 0.01**0.3)
    first = ((minimum + 1) | 15) + 1
    assert minimum == 64 and first == 80
    trace = checks = 0
    for start in range(0, 512, batch):
        for y in range(0, height, band):
            trace += 1
            if trace + checks == command:
                return (start, start + batch, y, min(height, y + band)), checks, band
        end = start + batch
        if adaptive and end >= first and end % 16 == 0:
            checks += 1
            if trace + checks == command:
                raise ValueError(
                    "A convergence dispatch cannot have a fused tracing label"
                )
    raise ValueError(command)


def main(root):
    logs = root / "round1"
    dest = root / "core/round65"
    events = (logs / "timing_eq6.log").read_text().splitlines()
    rows = []
    excerpt = []
    for line in events:
        if line.startswith(("retry nb", "GPU benchmark failed before CPU fallback")):
            excerpt.append(line)
        if line.startswith("retry nb") and "speaker_light" in line:
            test = line.split()[1]
            trial = line.split()[3].strip("():")
            serial = False
        elif (
            line.startswith("GPU benchmark failed before CPU fallback")
            and "Metal retry failed" in line
        ):
            serial = True
            test = "nb_auto_a0.01"
            trial = "internal"
        else:
            continue
        hit = list(TRACE.finditer(line))[-1]
        cmd, code, lo, hi, top, end = map(int, hit.groups()[:6])
        coords, checks, band = locate(cmd, "a0.01" in test, serial)
        assert coords == (lo, hi, top, end)
        rows.append(
            {
                "config": test,
                "attempt": trial,
                "command": cmd,
                "code": code,
                "message": hit.group(7),
                "sample_begin": lo,
                "sample_end": hi,
                "row_begin": top,
                "row_end": end,
                "nominal_band": band,
                "prior_adaptive_checks": checks,
                "primary_paths_upper_bound": 1280 * (end - top) * (hi - lo),
            }
        )
    assert [r["command"] for r in rows] == [33, 75, 138, 707, 468]
    assert [r["prior_adaptive_checks"] for r in rows] == [0, 0, 0, 13, 0]
    classic = [
        x
        for x in (logs / "eq6_resume.log").read_text().splitlines()
        if x.startswith("retry nb_auto speaker_light")
    ]
    assert len(classic) == 1 and "command 1 failed" in classic[0]
    excerpt.extend(["", "eq6c / NB_RENDER_CORE=0", *classic])
    (dest / "callbacks.log").write_text("\n".join(excerpt) + "\n")
    with (dest / "speaker.csv").open("w") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(
        "Five independently reconstructed trace indices and the original-path incident verified."
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())

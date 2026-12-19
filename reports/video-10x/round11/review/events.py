"""Archive independent diagnostics without assuming that success implies zero retries."""

import re
import json
from hashlib import sha256
from audit import keys, p, write

r = p.parents[2] / ".experiment/r11"


def scan():
    logs = []
    ticks = []
    issues = []
    for k in keys:
        for category, folder in [
            ("auto", r / f"deliver-{k}"),
            ("stock", r / f"deliver-{k}-64"),
            ("reference", r / f"{k}-ref256"),
        ]:
            for file in sorted(folder.rglob("*.log")):
                name = str(file.relative_to(r))
                payload = file.read_bytes()
                body = payload.decode(errors="replace").splitlines()
                frame_count = 0
                events = 0
                for line in body:
                    if line.startswith("frame ") and " at " in line:
                        fields = line.split()
                        ticks.append(
                            dict(
                                scene=k,
                                side=category,
                                file=name,
                                frame=int(fields[1]),
                                confirmed_s=float(fields[3].rstrip("s")),
                            )
                        )
                        frame_count += 1
                    if line.startswith(("nb:", "slot_retry", "duplicate source")) or re.search(
                        r'panic|Err\W|error|incomplete|hang|"ok":false', line, re.I
                    ):
                        issues.append(
                            dict(
                                scene=k, side=category, file=name, after_count=frame_count, event=line[:480]
                            )
                        )
                        events += 1
                logs.append(
                    dict(
                        scene=k,
                        side=category,
                        file=name,
                        sha=sha256(payload).hexdigest(),
                        frames=frame_count,
                        events=events,
                    )
                )
    write("drivers.csv", logs)
    write("stock-timestamps.csv", ticks)
    write("events.csv", issues)
    for k in keys:
        log = json.loads((p / (k + ".json")).read_text())
        for j, job in enumerate(log["attempts"]):
            if job["code"]:
                src = r / f"deliver-{k}" / job["file"]
                (p / f"{k}-failure{j}.txt").write_text(src.read_text().replace(str(p.parents[2]), "."))
    print("Driver logs", len(logs), "events", len(issues))


if __name__ == "__main__":
    scan()

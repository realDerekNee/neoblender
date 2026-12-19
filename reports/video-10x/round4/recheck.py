"""Independently audit only stock intervals where macOS reported a GPU error.

Never changes the stock executable or candidate. Keep the original media and
report both denominators, so hardware failures cannot produce a speed claim.
"""

import datetime
import json
import os
import re
import subprocess as sp
import time

from capture import tmp, here, sha, check, join

record = here / "blind-recheck.jsonl"
audit = tmp / "audit-stock"


def command_errors(pid, when):
    query = f'process == "original" AND processID == {pid} AND eventMessage CONTAINS "command buffer was aborted"'
    raw = sp.check_output(
        ["/usr/bin/log", "show", "--style", "compact", "--start", when, "--predicate", query], text=True
    )
    if not raw.startswith("Timestamp"):
        raise RuntimeError("no access to system log")
    return [line for line in raw.splitlines() if "(Metal)" in line]


def events():
    runs = []
    lines = (tmp / "original.log").read_text().splitlines()
    for s in lines:
        m = re.match(r"^(\d+:\d+:\d+) blind-(.+) begin$", s)
        if m:
            runs.append(m.groups())
    bad = set()
    for s in (here / "metal-events.txt").read_text().splitlines():
        if " original[" in s and runs[0][0] <= s[11:19] <= lines[-1][:8]:
            bad.add([k for stamp, k in runs if stamp <= s[11:19]][-1])
    return bad


def repeat(row, attempt):
    key = row["key"]
    spec = key + f"-check-{attempt}"
    out = audit / (spec + (".mp4" if row["mode"] == "fine" else ""))
    t = time.perf_counter()
    when = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(when, spec, flush=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("NB_", "HB_", "NEOBLENDER_"))}
    env["NB_CACHE_DIR"] = str(tmp / "cache")
    args = [
        tmp / "original",
        tmp / "blind",
        "1920",
        "1080",
        str(row["spp"]),
        row["mode"],
        str(row["start"]),
        str(row["count"]),
        out,
    ]
    with (audit / (spec + ".stderr")).open("w") as f:
        proc = sp.Popen(args, env=env, stdout=sp.PIPE, stderr=f, text=True)
        stdout = proc.communicate()[0]
    process = time.perf_counter() - t
    err = (audit / (spec + ".stderr")).read_text()
    flags = [
        line
        for line in err.splitlines()
        if any(t in line.lower() for t in ("failed", "error", "panic", "fallback", "hang"))
    ]
    valid = not proc.returncode and not flags and json.loads(stdout)["frames"] == row["count"]
    if row["mode"] == "fine" and valid:
        valid = check(out, row["count"])
    if row["mode"] == "ref" and valid:
        valid = all((out / f"{i:03}.png").is_file() for i in [row["start"], row["start"] + 1])
    extra = command_errors(proc.pid, when)
    entry = dict(
        key=key,
        file=out.name,
        process=process,
        code=proc.returncode,
        flags=flags,
        pid=proc.pid,
        events=extra,
        ok=bool(valid and not extra),
        clock=time.perf_counter() - t,
    )
    if out.is_file():
        entry["sha256"] = sha(out)
    with record.open("a") as f:
        print(json.dumps(entry), file=f)
    print("accepted", entry["ok"], len(extra), flush=True)
    return entry


def main():
    audit.mkdir(exist_ok=True)
    logs = [json.loads(s) for s in (here / "blind-stock.jsonl").read_text().splitlines()]
    bad = events()
    # The first run recorded these errors. Future reruns will differ.
    assert bad.issubset({r["key"] for r in logs})
    print("flagged", sorted(bad), flush=True)
    hist = [json.loads(s) for s in record.read_text().splitlines()] if record.exists() else []
    for r in sorted(logs, key=lambda r: r["mode"] != "ref"):
        if r["key"] not in bad:
            continue
        previous = [h for h in hist if h["key"] == r["key"]]
        if any(v["ok"] for v in previous):
            continue
        for i in range(len(previous), 12):
            v = repeat(r, i)
            hist.append(v)
            if v["ok"]:
                break
        else:
            raise RuntimeError(f"too many failures at {r['key']}")
    accepted = {r["key"]: r for r in hist if r["ok"]}
    t = time.perf_counter()
    raw = json.loads((here / "blind-stock.json").read_text())
    pieces = []
    success = 0.0
    for name in raw["chunks"]:
        if name in accepted:
            item = accepted[name]
            success += item["process"]
            pieces.append(dict(file=item["file"]))
        else:
            (item,) = [r for r in logs if r["key"] == name]
            src = tmp / ("blind-" + name + ".mp4")
            assert sha(src) == item["sha256"]
            success += item["process_s"]
            pieces.append(dict(file="../" + src.name))
    dest = join(audit, pieces)
    assert check(dest, 240)
    cost = time.perf_counter() - t
    wall = (
        json.loads((here / "blind-wall.json").read_text())["wall"]
        + sum(r["clock"] for r in hist if r["key"].startswith("fine64"))
        + cost
    )
    refs = {}
    for key, v in accepted.items():
        if key.startswith("truth"):
            i = int(key.split("-")[1])
            for n in (i, i + 1):
                refs[str(n)] = v["file"]
    details = dict(
        success=success + cost, wall=wall, join=cost, sha256=sha(dest), pieces=pieces, ref_folders=refs
    )
    (here / "blind-audit.json").write_text(json.dumps(details, indent=2) + "\n")


if __name__ == "__main__":
    main()

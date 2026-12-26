"""Match guarded first-capture timestamps to other clients' observed submissions.

Uses relative offsets only. A busy interval is not proof of preemption.
"""
from pathlib import Path
from collections import defaultdict
import hashlib
import json
import re
import sys

if __package__:
    from .occupancy import classify
else:
    from occupancy import classify

SCENES = ("spring", "phone_dark", "monster", "classroom", "junk-shop")
STAGE = re.compile(r"NB_REVIEW_STAGE i=(\d+) label=(.+?) ms=([0-9.]+)$", re.M)
CLOCK = re.compile(r"NB_REVIEW_CLOCK pid=(\d+) i=(\d+) start=([0-9.]+) end=([0-9.]+) completed_ns=(\d+)")


def group(client):
    name = client['creator'] or ''
    return ("Chrome" if name.startswith("Google Chrome") else name
            if name in ("WindowServer", "Finder", "ffmpeg", "Blender") else "other")


def data(path):
    return json.loads(path.read_text())


def audit(folder):
    meta = data(folder/"summary.json")
    opened = folder/"first-opening.json"
    admission = data(opened) if opened.is_file() else {}
    out = dict(scene=meta["scene"], sha=meta.get("revision") or meta["revisions"]["candidate"],
               admission_s=admission.get("wait_s"), last_load_pct=admission.get("load_pct", [])[-2:],
               status=meta["status"], workers=0, ticket_s=None, stop=None, recorded=[])
    receipts = list((folder/"tickets").glob("*-candidate/lease.json"))
    if not receipts:
        return out
    receipt, = receipts
    ticket = data(receipt)
    out.update(workers=len(ticket["commands"]), ticket_s=ticket["held"], ticket_valid=ticket["valid"],
               lease_sha256=hashlib.sha256(receipt.read_bytes()).hexdigest())
    if ticket["ticket"] != receipt.parent.name:
        raise ValueError("wrong ticket")
    evidence = meta.get("stop", {})
    if evidence.get("ticket") == ticket["ticket"] and evidence.get("sha256") != out["lease_sha256"]:
        raise ValueError("changed lease")
    if not out['workers']:
        out['stop'] = ticket.get('error')
        return out
    command, = ticket["commands"]
    log = receipt.parent/command["log"]
    raw = log.read_bytes()
    log_sha = hashlib.sha256(raw).hexdigest()
    if log_sha != ticket["files"][log.name]:
        raise ValueError("log changed")
    text = raw.decode(errors="replace")
    track = folder/(ticket["ticket"]+".jsonl")
    with track.open() as f:
        observations = list(map(json.loads, f))
    samples = [r for r in observations if r["kind"] == "sample"]
    if not samples:
        raise ValueError("missing GPU observations")
    stages = STAGE.findall(text)
    clocks = CLOCK.findall(text)
    out.update(log_sha256=log_sha, observer_sha256=hashlib.sha256(track.read_bytes()).hexdigest(),
               rc=command["rc"], registered_competitors=sorted(set(n for i,n in ticket["competitors"])),
               device=re.findall(r"NB_REVIEW_DEVICE rt=1 limit_ms=100 name=(.+?) registry=", text),
               limits=re.findall(r"NB_REVIEW_LIMIT ms=([0-9.]+) status=(\d+)", text))
    registries = set(re.findall(r"NB_REVIEW_DEVICE rt=1 limit_ms=100 name=.+? registry=(\d+)", text))
    if clocks and (len(registries) != 1 or any(str(s['registry']) not in registries for s in samples)):
        raise ValueError("monitor and renderer device mismatch")
    if (len(stages) != len(clocks) or len({i for _,i,*_ in clocks}) != len(clocks)
            or len({i for i,*_ in stages}) != len(stages)):
        raise ValueError("duplicate or missing stage clock")
    clocks_by_id = {c[1]: c for c in clocks}
    if clocks_by_id.keys() != {s[0] for s in stages}:
        raise ValueError("unpaired stage clock")
    pids = {command["pid"]} | {int(c[0]) for c in clocks}
    out["slow"] = []
    for n, label, ms in stages:
        pid, i, start, end, completed = clocks_by_id[n]
        lo, hi = round(float(start)*1e9), round(float(end)*1e9)
        if n!=i or not 0 < lo < hi <= int(completed) or abs((hi-lo)/1e6-float(ms)) > .00001:
            raise ValueError("invalid command times")
        if not samples[0]['begin']['uptime_ns'] <= lo <= hi <= samples[-1]['end']['uptime_ns']:
            raise ValueError("command outside observation period")
        seen = defaultdict(set)
        for sample in samples:
            for client in sample["clients"]:
                t = client.get("lastSubmittedTime") or 0
                if client['pid'] is not None and client['pid'] not in pids and lo <= t <= hi:
                    seen[group(client)].add(round((t-lo)/1e6,3))
        nearest = min(samples, key=lambda s: abs(s["begin"]["uptime_ns"]+s["end"]["uptime_ns"]-lo-hi))
        middle = (nearest["begin"]["uptime_ns"]+nearest["end"]["uptime_ns"])/2
        row = dict(i=int(n), label=label, ms=float(ms), nearby_load_pct=nearest["utilization"],
                   sample_offset_ms=round((middle-(lo+hi)/2)/1e6,3),
                   submissions_ms={k:sorted(v) for k,v in seen.items()})
        if float(ms) >= 100:
            row["load_class"] = classify(observations, pids, lo, hi)
            out["slow"].append(row)
        out["recorded"].append(row)
    if out['limits']:
        if not out['recorded'] or float(out["limits"][-1][0])!=out["recorded"][-1]["ms"]:
            raise ValueError("unknown offending command")
        out["stop"] = out["recorded"][-1]
    elif command['rc']:
        out["stop"] = ticket.get('error')
    return out


if __name__ == "__main__":
    base = Path(sys.argv[1])
    results = [audit(base / name / "capture") for name in SCENES]
    (base/"windows.json").write_text(json.dumps(results, indent=2, ensure_ascii=False)+"\n")
    for x in results:
        print(x["scene"], x["status"], x["workers"], x["stop"])

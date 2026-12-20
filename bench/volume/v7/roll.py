"""Locked protocol. Append one unused camera time at the end of a short take.
Only code under take/ enters development scores. No timing is inferred from process length.
"""

from slot import base
from trial import batch
from new_refs import shot, k, times
from references import frames, names, root
from evidence import load
from build import stamp
from pathlib import Path
import json, sys, hashlib, os


def freeze(tag, options):
    d = base / tag
    cfg = dict(source=stamp(), **options)
    assert set(options) == set(names)
    assert cfg["source"] == (d / "source").read_text()
    cfg["binary"] = hashlib.sha256((d / "volume_frames").read_bytes()).hexdigest()
    cfg["controls"] = {"crescent": options["perfume"]}
    cfg["test_set"] = 0
    cfg["positions"] = times[0]
    with (d / "freeze.json").open("x") as f:
        json.dump(cfg, f, sort_keys=True, indent=2)


def publish(src, dest, label, output):
    dest.mkdir(exist_ok=True, parents=True)
    for suffix in (".png", ".nb"):
        a = src / (label + suffix)
        b = dest / (output + suffix)
        if not b.exists():
            os.link(a, b)
        assert a.samefile(b)
    cost = dest / "cost.jsonl"
    rows = load(cost) if cost.exists() else []
    (item,) = [x for x in load(src / "cost.jsonl") if x["name"] == label]
    item["name"] = output
    if not any(q["name"] == output for q in rows):
        with cost.open("a") as f:
            print(json.dumps(item), file=f)
    else:
        assert item in rows


def record(tag, n, group):
    d = base / tag
    cfg = json.loads((d / "freeze.json").read_text())
    assert cfg["source"] == (d / "source").read_text()
    assert cfg["binary"] == hashlib.sha256((d / "volume_frames").read_bytes()).hexdigest()
    spp, minimum = cfg[n]
    j = cfg["test_set"]
    assert cfg["positions"] == times[j]
    assert n in names
    plan = [(n, i) for i in (31, 36, 6, 16, 21, 26, 60, 1, 11, 41, 46, 51, 56)]
    assert sorted(i for _, i in plan) == list(frames)
    # Same shader, same budget. Test image last, with its own source.
    plan.insert(3 if n == "perfume" else 6, (n, 0))
    if n == "perfume":
        plan.insert(2, ("crescent", 36))
    size = 5 if n == "perfume" else 7
    for index in range(0, len(plan), size):
        if group == "first" and index:
            break
        selected = plan[index : index + size]
        folder = d / "sessions" / n / str(index)
        tasks = []
        for subject, i in selected:
            if i:
                p = base.parent / "vol5/edition" / subject / f"{i-1:03d}.nb"
                image = p.read_text()
            else:
                image = shot(n, times[j][n])
                p = root / (k(n, j) + ".nb")
                if not p.is_file():
                    with p.open("x") as f:
                        f.write(image)
                assert p.read_text() == image
            label = f"{i-1:03d}" if i and subject == n else ("901" if i else "900")
            tasks.append((label, image))
        if not (folder / "cost.jsonl").exists():
            batch(d, folder, n, tasks, spp, minimum)
        costs = load(folder / "cost.jsonl")
        assert len(costs) == len(tasks)
        for (label, image), (subject, i), row in zip(tasks, selected, costs):
            assert (
                row["spp"] == spp
                and row["name"] == label
                and (folder / (label + ".nb")).read_text() == image
            )
            dest = d / ("take" if i else "anonymous") / subject
            publish(folder, dest, label, f"{i-1 if i else j:03d}")
        print(n, index, len(tasks), "saved", flush=True)


if __name__ == "__main__":
    mode, tag = sys.argv[1:3]
    if mode == "freeze":
        freeze(tag, {n: [int(a), int(b)] for n, a, b in [z.split(",") for z in sys.argv[3:]]})
    else:
        assert mode in ("first", "all")
        for n in sys.argv[3:]:
            record(tag, n, mode)

"""Paired byte-equivalence test. A zero-difference shader is a prerequisite for skipping paths."""

from job13 import b, r, p, t, measure
from film13 import scene
from hashlib import sha256
import numpy as np
import sys
import json

cases = ["cone", "cloister", "attic"]
# Independent GOP starts. F100..103 also exercise the update and history path.
positions = [(100, 4), (0, 1), (220, 1)]


def trial(fd, k, start, n, mode, folder, probe=False):
    d = scene(k)
    packet = 1 if mode == "ordinary" else 4
    out = folder / k / f"{start:03}" / (mode + ("-fresh" if probe else ""))
    out.mkdir(parents=True)
    env = {"NB_ANIM_ORDERED_PACKET": str(packet), "NB_ANIM_PACKET_PROGRAM": mode}
    if start == 100 and not probe:
        env["NB_ANIM_SHUTTER_DUMP"] = str(out)
    if probe:
        env["NB_ANIM_STABLE_SPP"] = "12"
    for attempt in range(2):
        file = out / f"{attempt}.rgba"
        row, lines = b.run(
            fd,
            [r / "local", d, "1920", "1080", "64", "raw64", str(start), str(n), file],
            out / f"{attempt}.log",
            **env,
        )
        if not row["code"]:
            break
        if "panic" in str(row) and "Metal" not in str(lines):
            break
    assert not row["code"] and file.stat().st_size == b.N * n, (k, mode, lines[-10:])
    assert [int(x.split()[1]) for x in lines if x.startswith("frame ") and " at " in x] == list(
        range(start, start + n)
    )
    config = [
        list(map(int, (x.split()[1], x.split()[3]))) for x in lines if x.startswith("ordered_packet ")
    ]
    if packet > 1:
        assert len(config) == n and all(x[0] == (1 if mode == "scalar" else packet) for x in config)
    stats = [list(map(int, x.split()[1:])) for x in lines if x.startswith("stable_spp ")]
    raw = [sha256(b.pixels((file, i))).hexdigest() for i in range(n)]
    hist = b.read(t / (k + "-64.json"))["native"]["groups"][start // 20]["frames"][:n]
    return dict(
        scene=k,
        first=start,
        mode=mode,
        job=row,
        config=config,
        probe=probe,
        local=stats,
        sha=raw,
        vs_r12=sum(x == y["sha"] for x, y in zip(raw, hist, strict=True)),
        file=str(file.relative_to(r)),
    )


def diff(ref, test):
    root = (r / ref["file"]).parent
    cand = (r / test["file"]).parent
    aov = {}
    for name in ["c", "a", "n"]:
        orig = root / (name + ".f32")
        if orig.exists() and not test["probe"]:
            path = cand / orig.name
            old = np.fromfile(orig, "f").reshape(-1, 4)
            new = np.fromfile(path, "f").reshape(-1, 4)
            delta = np.abs(new[:, :3] - old[:, :3]) / 64
            aov[name] = dict(
                changed=int(np.count_nonzero(delta.max(1))),
                aux=int(np.count_nonzero(old[:, 3] != new[:, 3])),
                max_change=float(delta.max()),
                mean_change=float(delta.mean(dtype="f8")),
                sha=b.digest(path),
            )
    change = []
    for j in range(len(test["sha"])):
        orig = np.frombuffer(b.pixels((r / ref["file"], j)), dtype=np.uint8).reshape(-1, 4)
        new = np.frombuffer(b.pixels((r / test["file"], j)), dtype=np.uint8).reshape(-1, 4)
        change.append(int(np.count_nonzero(np.any(orig != new, axis=1))))
    test.update(aov=aov, changed=change, identical=ref["sha"] == test["sha"])


def measure_all():
    b.r = r
    folder = r / "eq"
    rows = []
    result = dict(exe=b.digest(r / "local"), comparisons=rows)
    with measure("matched-shader") as (fd, meter):
        for k in cases:
            for start, n in positions:
                controls = {}
                for mode in ["ordinary", "legacy", "lobes", "common"]:
                    if mode == "lobes" and k == "attic":
                        # The legacy metal material already keeps all lobes.
                        continue
                    row = trial(fd, k, start, n, mode, folder)
                    rows.append(row)
                    controls[mode] = row
                    diff(controls["ordinary"], row)
                    print(k, start, mode, row["changed"], row["vs_r12"], flush=True)
                    b.save(folder / "progress.json", result)

        for ref in [x for x in rows if x["mode"] == "ordinary"]:
            row = trial(fd, ref["scene"], ref["first"], len(ref["sha"]), "scalar", folder)
            diff(ref, row)
            rows.append(row)
    result["lock"] = meter
    return result


def recover():
    # The all-scenes stop condition fired at the end of this run. All raw
    # controls were saved. Only auxiliary scalar stdout was not checkpointed.
    folder = r / "eq"
    result = b.read(folder / "progress.json")
    assert result["exe"] == b.digest(r / "local")
    rows = result["comparisons"]
    for ref in [x for x in rows if x["mode"] == "ordinary"]:
        k, start, n = ref["scene"], ref["first"], len(ref["sha"])
        path = folder / k / f"{start:03}" / "scalar" / "0.rgba"
        lines = path.with_suffix(".log").read_text().splitlines()
        confirmed = [int(x.split()[1]) for x in lines if x.startswith("frame ") and " at " in x]
        assert confirmed == list(range(start, start + n)) and path.stat().st_size == b.N * n
        config = [
            list(map(int, (x.split()[1], x.split()[3]))) for x in lines if x.startswith("ordered_packet ")
        ]
        assert config == [[1, 0]] * n
        raw = [sha256(b.pixels((path, i))).hexdigest() for i in range(n)]
        hist = b.read(t / (k + "-64.json"))["native"]["groups"][start // 20]["frames"][:n]
        row = dict(
            scene=k,
            first=start,
            mode="scalar",
            probe=False,
            confirmed=confirmed,
            config=config,
            sha=raw,
            vs_r12=sum(x == y["sha"] for x, y in zip(raw, hist, strict=True)),
            file=str(path.relative_to(r)),
        )
        diff(ref, row)
        rows.append(row)
    acquired, released = [
        json.loads(x)
        for x in (p / "handoffs.jsonl").read_text().splitlines()
        if json.loads(x)["task"] == "R13-matched-shader"
    ]
    assert acquired["event"] == "acquired" and released["event"] == "released"
    result["lock"] = dict(
        acquired,
        end=released["at"],
        wall=released["at"] - acquired["begin"],
        deadline_s=240,
        source="handoffs.jsonl, conservative through release, not used to time a delivery",
    )
    return result


def save(result):
    # A global byte-equality claim failed. Retain the rejection and apply
    # the same zero-difference rule separately to each eligible input.
    trial_rows = result["comparisons"]
    result["mode"] = "lobes"
    passed = {}
    for k in cases:
        pick = [x for x in trial_rows if x["scene"] == k and x["mode"] == "lobes"]
        if not pick:
            pick = [x for x in trial_rows if x["scene"] == k and x["mode"] == "legacy"]
            assert all(mask & 2 == 0 for row in pick for size, mask in row["config"])
        assert len(pick) == 3
        passed[k] = all(x["identical"] for x in pick)
    result["eligible"] = passed
    result["pass"] = all(passed.values())
    b.save(p / "equivalence.json", result)
    print("byte equality", passed)


if __name__ == "__main__":
    save(recover() if "--recover" in sys.argv else measure_all())

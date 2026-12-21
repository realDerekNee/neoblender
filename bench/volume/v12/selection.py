"""Paired lamp-selection diagnostic. Change only use_light_tree on
in-memory copies. Never replace the requested product profile.
"""

from sources import *
from intervals import PARTS
from pathlib import Path
import sys

arms = {
    "stock": ("amounts", "amounts", {}),
    "marginal": ("marginal", "marginal", {}),
    "all": ("cov1", "coverage", {"NB_BRANCH_COVERAGE": 1}),
}


def collect():
    cfg = json.loads(rna.read_text())
    assert cfg["cycles"]["use_light_tree"]
    cfg["cycles"]["use_light_tree"] = False
    flat = root / "flat.json"
    flat.write_text(json.dumps(cfg))
    seeds = [141211 + 1193 * i for i in range(32)]
    cases = [(f"cy-{i}", seeds[i : i + 8]) for i in range(0, 32, 8)] + [
        (k, v) for k, v in arms.items()
    ]
    for n in range(12):
        todo = [
            (k, v) for k, v in cases if not (proof / ("flat-" + k + ".ok")).exists()
        ]
        if not todo:
            return
        try:
            with ticket(f"selection-{os.getpid()}-{n}", 141) as run:
                start = time.monotonic()
                for key, v in todo:
                    if time.monotonic() - start > 104:
                        break
                    name = f"nonuniform-check-{key}-{os.getpid()}-{n}"
                    if key.startswith("cy-"):
                        z = refs / "rejected" / name
                        z.mkdir(exist_ok=False)
                        jobs = [
                            [36, 796, 707, 32, 32, 1024, s, z / f"flat-{s}.npz"]
                            for s in v
                        ]
                        reference(name, jobs, runner=run, control="flat")
                        for *_, dest in jobs:
                            assert not (refs / dest.name).exists()
                            dest.rename(refs / dest.name)
                        z.rmdir()
                    else:
                        rows = [
                            [36, f"n-{s}", 1024, s, 806, 717, 12, 12]
                            for s in (61001 + 1031 * i for i in range(32))
                        ]
                        d = launch(
                            run,
                            name,
                            rows,
                            build=v[1],
                            NB_BRANCH_LEDGER=1,
                            NB_PROBE_CYCLES_JSON=flat,
                            **v[2],
                        )
                        assert not (root / ("flat-" + key)).exists()
                        d.rename(root / ("flat-" + key))
                    (proof / ("flat-" + key + ".ok")).write_text(name + "\n")
        except RuntimeError as exc:
            if not isinstance(exc.args[0], tuple) or exc.args[0][1] != 75:
                raise
            print("Rejected whole child. Requeueing under FIFO.", flush=True)
    raise RuntimeError("Retry budget")


def analyze():
    reports = []
    changes = []
    data = []
    residual = []
    lamp = []
    metrics = names + list(PARTS[:-1])

    def aggregate(src, key, setting):
        if key == "cycles":
            g, h = cams(sorted(refs.glob(src + "-*.npz")), setting, "tiny")
            residual.extend(h)
            d = cycles(sorted(refs.glob(src + "-*.npz")), key, np.s_[10:22, 10:22])
        else:
            g = [
                z
                for z in neo_logs((root / src).glob("n-*.events.csv"), key, "tiny")
                if z["clamp"] == "on"
            ]
            d = native(root / src, key, ledger=False)[0]
        g.sort(key=lambda x: int(x["seed"]))
        v = matrix(d, key)
        assert len(g) == len(v) == 32 and sorted({int(z["seed"]) for z in d}) == [
            int(z["seed"]) for z in g
        ]
        tab = []
        for row, t in zip(g, v):
            assert abs(t[-1] - row["Sum"]) < 2e-5
            obs = [row[k] for k in names] + list(t[:3])
            data.append(
                dict(arm=key, tree=setting, seed=row["seed"], **dict(zip(metrics, obs)))
            )
            tab.append(obs)
        return np.array(tab)

    for tag in ("on", "flat"):
        gold = aggregate("groups" if tag == "on" else "flat", "cycles", tag)
        if tag == "on":
            original = gold
            on = {}
        else:
            changes.extend(paired(gold - original, "cycles", metrics))
        for mode, (source, *rest) in arms.items():
            a = aggregate(source if tag == "on" else "flat-" + mode, mode, tag)
            reports.extend(contrast(a, gold, tag + "_" + mode, metrics))
            if tag == "on":
                on[mode] = a
            else:
                changes.extend(paired(a - on[mode], mode, metrics))
                reports.extend(
                    contrast(a - on[mode], gold - original, "change_" + mode, metrics)
                )
    for name, records in [
        ("ci", reports),
        ("effects", changes),
        ("seeds", data),
        ("check", residual),
    ]:
        save(out / ("selection-" + name + ".csv"), records)


if __name__ == "__main__":
    if sys.argv[1] == "baseline":
        arms.pop("marginal")
    if sys.argv[1] == "run":
        collect()
    analyze()

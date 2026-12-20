"""Compare interface variants, held-out scenes and the original physical controls."""
import argparse
from pathlib import Path
import statistics

from paired import prepare, run, render_batch, collect, accept
from repeat import read, import_pair
from interfaces import cases
import common
import portcheck


def evaluate(folder, binary):
    scores = collect(folder, read(folder/"recipes.json"), binary)
    def passed(r):
        return r["passed"] and r["spatial_passed"]
    print(folder, binary, len(scores), "pass", sum(map(passed, scores.values())))
    coats = [k[:-5] for k in scores if k.endswith("_bare")]
    for suffix in ("", "_bare") if coats else ():
        rows = [scores[k + suffix] for k in coats]
        print("coats"+suffix, len(rows), sum(map(passed, rows)),
              "median", statistics.median(r["nrmse_pct"] for r in rows))
    for k in ["glass_front", "glass_back", "r7993", "r9768", "r311", "r343", "alloy",
              "smooth_glass", "smooth_principled", "coat_100_24"]:
        if k in scores:
            print(k, round(scores[k]["delta_pct"], 4), round(scores[k]["nrmse_pct"], 4))
    return scores


def main(root, source, probes, controls, original, ports, more=()):
    work = []
    for label in ("noise", "retest", "regression", "extra"):
        path = root/"pilot"/label
        if not path.exists():
            import_pair(source/label, path)
        work.append((path, probes, False))
    path = root/"interfaces"
    if not path.exists():
        prepare(path, cases())
        work.append((path, ["split", *probes], True))
    else:
        if read(path/"recipes.json") != cases():
            raise ValueError("stale control scenes")
        work.append((path, probes, False))
    if original:
        for index, name in enumerate(("hold", "hold-walk")):
            path = root/"hold"/f"shard-{index:06}"
            if not path.exists():
                import_pair(source/name/"shard-000000", path)
            work.append((path, [probes[-1]], False))
    for path in more:
        if not (path/"split"/"scores.json").is_file():
            raise ValueError(f"unfinished baseline {path}")
        work.append((path, [probes[-1]], False))
    if ports:
        table = read(portcheck.MANIFEST)
        packs = portcheck.stage(list(table), table, root/"port-pairs", False)
    with render_batch() as batch:
        for path, names, cycles in work:
            run(path, names, batch=batch, cycles=cycles)
        if controls:
            report = root/("common-"+probes[-1])
            rec = common.stage(report, controls, probes[-1], batch)
        if ports:
            portcheck.enqueue(packs, batch)
    for path, names, _ in work:
        for name in names:
            evaluate(path, name)
    if controls:
        print("common gate", accept.report(report, rec))
    if ports:
        portcheck.score(packs, table, False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--source", type=Path, default=Path(".audit"))
    p.add_argument("--common", type=Path)
    p.add_argument("--hold", action="store_true")
    p.add_argument("--ports", action="store_true")
    p.add_argument("--probes", nargs="+", required=True)
    p.add_argument("--more", type=Path, nargs="+", default=[], help="additional scored shards to replay on the last probe")
    args = p.parse_args()
    main(args.root, args.source, args.probes, args.common, args.hold, args.ports, args.more)

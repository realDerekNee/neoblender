"""Read-only comparison of certified receipts. No thresholds, recipes or scores are rewritten."""
import csv
import hashlib
import json
import statistics
from pathlib import Path

import delivery13 as d

OLD = d.MARK.parent / "final"
NEW = d.DEST
FIRST_SHA = "556902f7f6995a235da414600b6c153308e971a6"
METRICS = ("noise_pct", "bias_pct", "worst_pct")


def read(path):
    return json.loads(path.read_text())


def csvrows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get_records(folder, key):
    """Use the recipe certified by the pre-existing scorer. Keep failed media diagnostic."""
    path = folder / (key + "-trials.csv")
    if not path.is_file():
        return []
    rows = [row for row in csvrows(path) if row["tag"] != "cycles"]
    cert = read(folder / "verified.json").get(key)
    if cert:
        rows = [r for r in rows if r["tag"] == cert["tag"] and int(r["cap"]) == cert["cap"]]
        assert sorted(int(r["seed"]) for r in rows) == sorted(cert["seeds"])
    elif key not in ("water", "volume"):
        return []
    for r in rows:
        assert r["head"] == read(folder / "registry.json")["head"] and r["clean"] == "True"
    return rows


def observed(folder, key, row):
    """No cold frames, no pooling seeds or versions when estimating repeated-frame variation."""
    if key in ("water", "volume"):
        return read(folder / key / ("neo-" + row["seed"]) / "result.json")["hot"]["ms"]
    if key in d.RENDERERS:
        tag = "-".join(row[k] for k in ("tag", "cap", "seed"))
        return read(folder / "stills" / key / tag / "record.json")["row"]["steps"]["ms"]
    a = folder / "huge" / key
    path = a / "timed.json"
    if str(read(path)["cap"]) != row["cap"]:
        path = a / ("timed-" + row["cap"] + ".json")
    data = read(path)
    assert str(data["seed"]) == row["seed"] and str(data["cap"]) == row["cap"]
    return data["ms"][1:]


def spread(series):
    return max(series) - min(series)


def compare(key, prev, cur):
    record = dict(scene=key, certified1=prev["certified"], certified2=cur["certified"])
    reasons = []
    if cur["certified"] != "True":
        reasons.append("同画质未通过或证据不全")
    before, after = get_records(OLD, key), get_records(NEW, key)
    if before and after:
        if {x["seed"] for x in before} != {x["seed"] for x in after}:
            reasons.append("种子不一致")
        pairs = [[observed(folder, key, r) for r in rows] for folder, rows in [(OLD,before),(NEW,after)]]
        assert all(len(ms) >= 2 and min(ms) > 0 for runs in pairs for ms in runs)
        medians = [statistics.median(statistics.median(ms) for ms in runs) for runs in pairs]
        spans = [max(spread(ms) for ms in runs) for runs in pairs]
        record.update(median1=medians[0], median2=medians[1], span1=spans[0], span2=spans[1])
        if medians[1] - medians[0] > max(spans):
            reasons.append("热帧中位数增加超过两版各自重复测量极差")
        for key_metric in METRICS:
            series = [[abs(float(x[key_metric])) for x in records] for records in (before,after)]
            threshold = max(map(spread, series)) if min(map(len, series)) > 1 else None
            record[key_metric + "_1"] = max(series[0])
            record[key_metric + "_2"] = max(series[1])
            record[key_metric + "_spread"] = threshold
            if max(series[1]) > max(series[0]):
                if threshold is None:
                    reasons.append(key_metric + " 增加且单种子无法证明处于波动内")
                elif max(series[1]) - max(series[0]) > threshold:
                    reasons.append(key_metric + " 增加超过两版各自种子极差")
    elif prev["certified"] == "True" and cur["certified"] == "True":
        reasons.append("缺少成对原始数据")
    record.update(ok=not reasons, reason="、".join(reasons))
    return record


def main():
    d.f.release()
    for folder, sha in [(OLD, FIRST_SHA), (NEW, d.f.FROZEN)]:
        assert read(folder/"registry.json")["head"] == sha
        assert all(row["head"] == sha for row in csvrows(folder/"summary.csv"))
    a, b = ({r["scene"]:r for r in csvrows(path/"summary.csv")} for path in [OLD, NEW])
    rows = [compare(k, a[k], b[k]) for k in d.FIRST]
    assert len(rows)==10 and len({r["scene"] for r in rows})==10
    complete = d.complete_suite()
    result = dict(first=FIRST_SHA, second=d.f.FROZEN, complete=complete,
                  eligible=complete and all(r["ok"] for r in rows), comparisons=rows,
                  input_sha256={str(path):digest(path) for root in (OLD,NEW)
                                for path in (root/"summary.csv",root/"verified.json",*sorted(root.glob("*-trials.csv")))})
    d.l.write(result, NEW/"regression.json")
    with (NEW/"regression.csv").open("w",newline="") as fp:
        writer=csv.DictWriter(fp,fieldnames=list(dict.fromkeys(k for row in rows for k in row)),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("COMPLETE",complete,"ELIGIBLE",result["eligible"])
    return result


if __name__=="__main__":
    main()

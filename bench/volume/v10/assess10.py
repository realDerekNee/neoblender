"""Score the R10 paired requirement and the earlier split-half gate independently."""

from metric10 import *
from review9 import native
from verify9 import passed, frames, sites
from gate9 import check
from locations9 import match


def extras(n, i, a, t):
    out = {}
    if n == "stage" and i == 60:
        e = at(a - t, 64, 640, 16, 72) @ W
        out.update(left=np.mean(e), left_rmse=rmse(e))
    if n == "perfume" and i == 56:
        zone = at(a, 1179, 360, 9, 90) @ W
        col = zone[:, 4]
        out.update(
            line=col.mean(),
            line_contrast=col.mean() - 0.5 * (zone[:, :2].mean() + zone[:, -2:].mean()),
            line_error=rmse(at(a - t, 1182, 360, 3, 90)),
        )
    return out


def classify(row):
    n, i = key(row)
    required = ["full", "frozen", "worst"]
    if n == "perfume":
        required += ["body", "grain"]
    if n == "stage" and i == 60:
        required += ["strip", "bias", "soft", "left"]
    return [
        k
        for k in required
        if (
            int(row["sse"]) > int(row["cy_sse"])
            if k == "full"
            else abs(float(row[k])) > abs(float(row["cy_" + k]))
        )
    ]


def summarize(rows):
    n = rows[0]["scene"]
    loss = [(i, classify(r)) for r in rows for _, i in [key(r)] if classify(r)]
    fail = [key(r)[1] for r in rows if not r["numeric"]]
    print(n, len(rows), "s", round(sum(r["seconds"] for r in rows), 3), "loss", loss, "split", fail)
    show(rows)
    for k in ["line", "line_contrast", "line_error", "left", "left_rmse"]:
        for r in rows:
            if k in r:
                print(k, np.round([r[p + k] for p in ("", "cy_", "ref_")], 4))
    if n == "perfume":
        q = [r for r in rows if int(r["frame"]) in sites]
        if q:
            print("glints ref/cand/hit/repeated, individual and total")
            keys = ["ref_glints", "glints", "matches", "repeat_matches"]
            totals = [sum(int(r[k]) for r in q) for k in keys]
            print(
                [(r["frame"], *(int(r[k]) for k in keys), round(r["f1"], 3)) for r in q],
                totals,
                round(2 * totals[2] / sum(totals[:2]), 5),
            )


def evaluate(tag, n):
    if tag == "cycles":
        rows = []
        for scene, i in cycles:
            if scene != n:
                continue
            e = cycles[n, i]
            v = check(n, i, Path(e["path"]))
            v.update(
                engine="Cycles",
                tag=e["tag"],
                sha256=sha(e["path"]),
                reference=sha(hero(n, i)),
                seconds=float(e["seconds"]),
            )
            assert v["sha256"] == e["sha256"] and v["reference"] == e["reference"]
            rows.append(v)
        assert passed((n, tag), {int(r["frame"]): r for r in rows})
        return rows
    directory = base / tag / "study" / n
    if not (directory / "cost.jsonl").exists():
        return []
    raw = native(directory, n)
    assert len(raw) == len(set(key(r) for r in raw))
    for row in raw:
        scene, i = key(row)
        filename = row["path"]
        row.update(pair(n, i, filename))
        t = load(hero(n, i))
        for ext, a in [("", load(filename)), ("cy_", load(cycles[n, i]["path"])), ("ref_", t)]:
            row.update({ext + k: v for k, v in extras(n, i, a, t).items()})
        row.update(deficits=" ".join(classify(row)), cy_seconds=float(cycles[n, i]["seconds"]))
        assert n == scene
    rows = sorted(raw, key=key)
    summarize(rows)
    print(
        "eligible",
        not any(classify(r) for r in rows) and passed((n, tag), {int(r["frame"]): r for r in rows}),
        flush=True,
    )
    return rows


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        allrows = []
        for n in ["stage", "phone", "perfume"]:
            allrows += evaluate(tag, n)
        dump(base / (tag + "-matched.csv"), allrows)

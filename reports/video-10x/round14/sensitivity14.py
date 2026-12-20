"""Post-run checks only. The time for the whole film always includes all failures."""

import sys
from score14 import delivery, g, keys, p, q


def pairs(k, verify):
    streams = [delivery(k, tag)[0] for tag in (k + "-64", k)]
    rows = []
    for i in range(0, 240, 20):
        row = dict(scene=k, first=i)
        for name, s in zip(("base", "new"), streams, strict=True):
            group = [j for j in s["jobs"] if i <= j["first"] < i + 20]
            assert [j["first"] + x for j in group for x in range(j["finished"])] == list(range(i, i + 20))
            row[name + "_s"] = sum(j["seconds"] for j in group)
            row[name + "_exits"] = sum(j["code"] != 0 for j in group)
            row[name + "_restarts"] = sum(len(j.get("retries", [])) for j in group)
        row["clean_pair"] = not any(row[n + suffix] for n in ("base", "new") for suffix in ("_restarts", "_exits"))
        row["ratio"] = row["base_s"] / row["new_s"]
        rows.append(row)
    (result,) = q.table(p / (k + "-result.csv"))
    for field, name in (("base_render", "base"), ("render", "new")):
        assert abs(float(result[field]) - sum(r[name + "_s"] for r in rows)) < 1e-6
    g.store(k + "-paired.csv", rows, verify)
    for tag, subset in (("all", rows), ("clean", [r for r in rows if r["clean_pair"]])):
        a, b = (sum(x[field] for x in subset) for field in ("base_s", "new_s"))
        print(k, tag, len(subset), "groups, render processes only", a, b, a / b if b else "n/a")


if __name__ == "__main__":
    for k in [k for k in keys if k in sys.argv] or keys:
        pairs(k, "--verify" in sys.argv)

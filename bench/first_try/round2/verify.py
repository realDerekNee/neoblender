"""Recompute the visual trial's counts from the published scores (Python 3)."""

import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
SEAL = "04468e3e281f76efd3d136b52f05b661c2eeb101d69a9997bc6aa9837ae6f876"


def rows(name):
    with (ROOT / (name + ".tsv")).open(encoding="utf-8", newline="") as fp:
        return list(csv.DictReader(fp, delimiter="\t"))


def check_development():
    paired = rows("paired-dev")
    dev = rows("development")
    assert [r["id"] for r in dev] == [f"D{i:02}" for i in range(1, 61)]
    assert len(dev) == len(paired)
    for d, p in zip(dev, paired):
        assert d["id"] == p["id"]
        for side in ("old", "new"):
            scores = [int(p[f"{side}_{k}"]) for k in ("fidelity", "beauty")]
            assert all(0 <= v <= 4 for v in scores)
            assert int(p[side + "_ok"]) == (min(scores) >= 3)
        assert (d["fidelity"], d["beauty"]) == (p["new_fidelity"], p["new_beauty"])
        assert int(d["passed"]) == (int(d["ran"]) and int(p["new_ok"]))
    misses = [d for d in dev if d["previous"] == "0"]
    assert len(misses) == 22
    for side in ("old", "new"):
        print(side, "dev", sum(int(p[side + "_ok"]) for p in paired), "/ 60")
    print("previous misses recovered", sum(int(d["passed"]) for d in misses), "/ 22")


def check_pairs():
    data = (ROOT / "holdout.tsv").read_bytes()
    assert hashlib.sha256(data).hexdigest() == SEAL
    requests = list(csv.reader(data.decode().splitlines(), delimiter="\t"))
    cases = {k: (category, parent) for k, category, parent, _ in requests}
    assert len(cases) == len(requests) == 20
    assert sum(cat in ("architecture", "motion") for cat, _ in cases.values()) >= 8
    attempts = defaultdict(list)
    for a in rows("attempts"):
        if a["id"] in cases:
            group = attempts[a["author"], a["id"]]
            assert int(a["attempt"]) == len(group) + 1
            group.append(a)
    assert len(attempts) == 40
    for stage, panels in (("entry", {"entry"}), ("final", {"plant", "cloud", "river"})):
        ballots = defaultdict(list)
        for vote in rows("votes"):
            if vote["panel"] in panels:
                ballots[vote["id"]].append(vote)
        summary = [r for r in rows("held") if r["stage"] == stage]
        assert len(summary) == len(cases)
        assert set(ballots) == {r["id"] for r in summary} == set(cases)
        for r in summary:
            k = r["id"]
            assert cases[k] == (r["category"], r["parent"])
            votes = ballots[k]
            assert len(votes) == len(panels) and {v["panel"] for v in votes} == panels
            counts = Counter(v["winner"] for v in votes)
            assert counts.keys() <= {"old", "new", "tie", "missing"}
            choice, count = counts.most_common(1)[0]
            assert r["winner"] == (choice if 2 * count > len(votes) else "tie")
            present = True
            for side in ("old", "new"):
                seq = attempts[r[side + "_author"], k]
                valid = [i for i, a in enumerate(seq, 1) if int(a["ran"])]
                expected = valid[0] if stage == "entry" and valid else (len(seq) if int(seq[-1]["ran"]) else 0)
                assert int(r[side + "_attempt"]) == expected
                present &= bool(expected)
                for field in ("art", "fit"):
                    key = f"{side}_{field}"
                    scores = [int(v[key]) for v in votes]
                    assert all(0 <= v <= 4 for v in scores)
                    assert round(mean(scores), 4) == float(r[key])
            assert (r["winner"] != "missing") == present
        paired = [r for r in summary if r["winner"] != "missing"]
        print(stage, "preferences", dict(Counter(r["winner"] for r in paired)))
        for cat in ("architecture", "motion"):
            print(cat, dict(Counter(r["winner"] for r in paired if r["category"] == cat)))
        for side in ("old", "new"):
            authors = {r[side + "_author"] for r in summary}
            assert len(authors) >= 3
            errors = [k for (a, k), seq in attempts.items() if a in authors and not int(seq[0]["ran"])]
            scores = [int(v[side + "_art"]) for r in paired for v in ballots[r["id"]]]
            print(side, "mean beauty", round(mean(scores), 3), "first errors", errors)


if __name__ == "__main__":
    check_development()
    check_pairs()

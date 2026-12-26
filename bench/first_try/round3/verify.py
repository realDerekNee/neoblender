"""Audit the sealed prompts, submission ledger, decoded ballots and scores with Python 3.9+."""

import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
SEAL = "af8d3745d6eccda709ca0c58c04ac4d85b78e66369a81d779983ff998b0f8622"
ARMS = ("old", "new")
PANELS = {"entry": ("entry",), "final": ("orchid", "alder", "tide")}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def rows(name):
    with (ROOT / (name + ".tsv")).open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t", strict=True)
        data = list(reader)
    headers = reader.fieldnames or []
    require(len(set(headers)) == len(headers), f"{name}: duplicate column")
    require(all(None not in r and None not in r.values() for r in data), f"{name}: wrong row width")
    return data


def index(name, field, expected):
    data = rows(name)
    keyed = {(r["stage"], r[field]): r for r in data}
    require(len(data) == len(keyed) and keyed.keys() == expected, f"{name}: missing, duplicate or extra rows")
    return keyed


def check(row, **values):
    key = "/".join(row[k] for k in ("stage", "panel", "group", "id", "arm", "attempt") if k in row)
    for field, want in values.items():
        got = row[field]
        ok = float(got) == want if isinstance(want, float) and got else got == str(want)
        require(ok, f"{key} {field}: expected {want!r}, got {got!r}")


def briefs():
    data = (ROOT / "holdout.tsv").read_bytes()
    require(hashlib.sha256(data).hexdigest() == SEAL, "holdout.tsv: wrong seal")
    prompts = list(csv.reader(data.decode("utf-8-sig").splitlines(), delimiter="\t"))
    cases = {k: (cat, parent, named) for k, cat, parent, _, named in prompts}
    main = [f"S{i:02}" for i in range(1, 21)]
    edits = [f"E{i:02}" for i in range(1, 5)]
    require(len(prompts) == 24 and set(cases) == set(main + edits), "unexpected task IDs")
    parents_ok = all(cases[k][1] == "-" for k in main) and all(cases[k][1] in main for k in edits)
    require(parents_ok, "invalid parents")
    arch = [k for k in main if cases[k][0] in ("architecture", "arch")]
    other = [k for k in main if k not in arch]
    motion = [k for k in other if cases[k][0] == "motion"]
    require(len(arch) == 10 and len(motion) == 5, "wrong architecture or motion count")
    return cases, dict(standalone=main, architecture=arch, non_architecture=other, motion=motion,
                       other_stills=[k for k in other if k not in motion], edits=edits)


def ledger(cases):
    runs = defaultdict(list)
    for a in rows("attempts"):
        k, arm = a["id"], a["arm"]
        seq = runs[k, arm]
        cat, parent, _ = cases[k]
        kind = "initial" if not seq else ("edit" if seq[-1]["ran"] == "1" else "repair")
        check(a, category=cat, parent=parent, attempt=len(seq) + 1, kind=kind,
              author=seq[0]["author"] if seq else a["author"])
        frames, total = int(a["frames"]), 3 if cat == "motion" else 1
        require(0 <= frames <= total, f"{k}/{arm}: invalid frame count")
        check(a, ran=int(frames == total))
        require(0 <= float(a["Y"]) <= 255 if frames == total else a["Y"] == "", f"{k}/{arm}: invalid Y")
        seq.append(a)

    require(set(runs) == {(k, arm) for k in cases for arm in ARMS}, "incorrect submission coverage")
    for (k, arm), seq in runs.items():
        parent, author = cases[k][1], seq[0]["author"]
        if parent != "-":
            check(seq[0], author=runs[parent, arm][0]["author"])
        require(author and sum(a["kind"] == "edit" for a in seq) <= 2, f"{k}/{arm}: author or edit limit")
        first = next((a for a in seq if a["ran"] == "1"), None)
        for a in seq:
            check(a, entry=int(a is first), final=int(a is seq[-1] and a["ran"] == "1"))
    authors = [Counter(runs[k, arm][0]["author"] for k in cases if cases[k][1] == "-") for arm in ARMS]
    require(all(sorted(c.values()) == [6, 7, 7] for c in authors) and set(authors[0]).isdisjoint(authors[1]),
            "expected six authors with 7/7/6 assignments per arm")
    pairs = {tuple(runs[k, arm][0]["author"] for arm in ARMS) for k in cases}
    require(len(pairs) == 3, "author assignments do not match across arms")
    return runs


def review(cases, runs, held):
    votes = defaultdict(list)
    for v in rows("votes"):
        stage, k = v["stage"], v["id"]
        cat, parent, named = cases[k]
        left, pick = v["left"], v["pick"]
        require(left in ARMS and v["note"].strip(), f"{k}: invalid side or missing explanation")
        complete = True
        check(v, category=cat, parent=parent, named=named)
        for arm in ARMS:
            for source in ([k] if parent == "-" else [k, parent]):
                complete &= any(a[stage] == "1" for a in runs[source, arm])
        require(pick in (("L", "R", "T") if complete else ("X",)), f"{k}: invalid preference {pick}")
        check(v, winner={"L": left, "R": "old" if left == "new" else "new", "T": "tie", "X": "missing"}[pick])
        votes[stage, k].append(v)

    require(votes.keys() == held.keys(), "ballot coverage mismatch")
    for (stage, k), row in held.items():
        cat, parent, named = cases[k]
        items = [s.strip() for s in named.split("；")]
        group = votes[stage, k]
        require(Counter(v["panel"] for v in group) == Counter(PANELS[stage]), f"{stage}/{k}: wrong panel")
        counts = Counter(v["winner"] for v in group)
        choice = next((arm for arm in ARMS + ("missing",) if counts[arm] > len(group) / 2), "tie")
        check(row, category=cat, parent=parent, named=named, winner=choice, old_votes=counts["old"],
              new_votes=counts["new"], ties=counts["tie"], missing=counts["missing"])
        for arm in ARMS:
            p = arm + "_"
            seq = runs[k, arm]
            selected = next((a for a in seq if a[stage] == "1"), None)
            ids = {p + "author": seq[0]["author"], p + "attempt": selected["attempt"] if selected else 0}
            check(row, **ids, **{p + "first_ran": seq[0]["ran"], p + "Y": selected["Y"] if selected else ""})
            for v in group:
                check(v, **ids)
                bits = v[p + "visible"]
                require(len(bits) == len(items) and set(bits) <= set("01"),
                        f"{stage}/{k}/{arm}: invalid visibility string")
                require(all(v[p + f] in ("0", "1", "2", "3", "4") for f in ("art", "fit")), f"{k}: bad score")
                if not selected:
                    check(v, **{p + "art": 0, p + "fit": 0, p + "visible": "0" * len(items)})
            scores = {p + f: round(mean(int(v[p + f]) for v in group), 4) if selected else ""
                      for f in ("fit", "art")}
            eligible = bool(selected) and (stage != "entry" or seq[0]["ran"] == "1")
            passed = eligible and min(scores.values()) >= 3
            item_votes = [col.count("1") for col in zip(*(v[p + "visible"] for v in group))]
            visible = "".join(str(int(n > len(group) / 2)) for n in item_votes)
            unseen = "；".join(item for item, bit in zip(items, visible) if bit == "0")
            check(row, **scores, **{p + "ok": int(passed), p + "visible": visible,
                                    p + "visible_votes": ",".join(map(str, item_votes)),
                                    p + "visible_pass": int(not unseen), p + "unseen": unseen})
    return votes


def main():
    cases, groups = briefs()
    runs = ledger(cases)
    held = index("held", "id", {(stage, k) for stage in PANELS for k in cases})
    votes = review(cases, runs, held)
    stats = index("summary", "group", {(stage, g) for stage in PANELS for g in groups})
    for (stage, g), s in stats.items():
        part = [held[stage, k] for k in groups[g]]
        wins = Counter(r["winner"] for r in part)
        check(s, n=len(part), items=sum(len(r["named"].split("；")) for r in part),
              old_wins=wins["old"], new_wins=wins["new"], ties=wins["tie"], missing=wins["missing"])
        for p in ("old_", "new_"):
            seen = [r for r in part if r[p + "attempt"] != "0"]
            check(s, **{p + f: sum(int(r[p + f]) for r in part) for f in ("first_ran", "ok", "visible_pass")})
            luminance = round(mean(float(r[p + "Y"]) for r in seen), 3) if seen else ""
            check(s, **{p + "rendered": len(seen), p + "Y": luminance,
                        p + "unseen_items": sum(r[p + "visible"].count("0") for r in part),
                        p + "unseen_ids": ",".join(r["id"] for r in part if r[p + "unseen"])})
            for f in ("fit", "art"):
                raw = [int(v[p + f]) for r in seen for v in votes[stage, r["id"]]]
                check(s, **{p + f: round(mean(raw), 4) if raw else ""})
        print(stage, g, len(part), "W/L/T/missing", *(wins[x] for x in ("new", "old", "tie", "missing")),
              "art", s["old_art"], "->", s["new_art"],
              "all visible", s["old_visible_pass"], "->", s["new_visible_pass"])


if __name__ == "__main__":
    main()

"""Audit the published round-four TSVs offline with Python 3.9+.

The audit stops on a discrepancy. A valid trial can fail either primary gate.
Image content and reviewer independence cannot be established from the TSVs.
"""

import csv
import hashlib
import io
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import NamedTuple

ROOT = Path(__file__).resolve().parent
MAIN = [f"T{i:02}" for i in range(1, 21)]
EDITS = [f"F{i:02}" for i in range(1, 4)]
SEALS = {
    "tasks": "403404a950a50b7a242e6c81de54e992ea4af681b2a7895213c13381875cf140",
    "edits": "0f5ba391d0ac9b4bd3aedb05dd2870468b481f9d479d335fb0de889d204e4361",
}
ARMS = ("old", "new")
AUTHORS = {
    "amber": (("birch", "azure"), ("delta", "cove"), ("eagle", "fjord")),
    "river": (("gold", "hare"), ("jade", "ink"), ("kelp", "lime")),
}
PANELS = {"entry": ("cedar", "flint", "silk"), "final": ("orchid", "alder", "tide")}


def require(ok, why):
    if not ok:
        raise ValueError(why)


class Case(NamedTuple):
    category: str
    parent: str
    named: str

    @property
    def items(self):
        return [s.strip() for s in self.named.split("；")]


def briefs():
    cases = {}
    for name, ids in (("tasks", MAIN), ("edits", EDITS)):
        data = (ROOT / (name + ".tsv")).read_bytes()
        require(hashlib.sha256(data).hexdigest() == SEALS[name], f"{name}: wrong seal")
        stream = io.StringIO(data.decode("utf-8-sig"), newline="")
        for k, cat, parent, prompt, named in csv.reader(stream, delimiter="\t", strict=True):
            require(k in ids and k not in cases, f"{name}: unexpected or duplicate {k}")
            require(parent in MAIN if k in EDITS else parent == "-", f"{k}: invalid parent")
            cases[k] = Case(cat, parent, named)
            require(cat.strip() and prompt.strip() and all(cases[k].items), f"{k}: empty field")
    require(set(cases) == set(MAIN + EDITS), "incomplete task list")
    arch = [k for k in MAIN if cases[k].category in ("architecture", "arch")]
    motion = [k for k in MAIN if cases[k].category == "motion"]
    rest = [k for k in MAIN if k not in arch]
    for start, count in ((0, 3), (7, 3), (14, 2)):
        block = set(MAIN[start:start + 7])
        require(len(block.intersection(arch)) == count and len(block.intersection(motion)) == 2,
                f"{MAIN[start]}: wrong mix of assignments")
    return cases, dict(standalone=MAIN, architecture=arch, non_architecture=rest, motion=motion,
                       other_stills=[k for k in rest if k not in motion], edits=EDITS)


def rows(folder, name):
    path = folder / (name + ".tsv")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t", strict=True)
        fields = reader.fieldnames or []
        require(fields and len(set(fields)) == len(fields), f"{path}: bad header")
        for row in reader:
            require(None not in row and None not in row.values(), f"{path}:{reader.line_num}: bad width")
            yield row


def index(folder, name, fields, expected):
    result = {}
    for row in rows(folder, name):
        key = tuple(row[f] for f in fields)
        require(key not in result and key in expected, f"{folder.name}/{name}: duplicate or unexpected {key}")
        result[key] = row
    require(result.keys() == expected, f"{folder.name}/{name}: missing {expected - result.keys()}")
    return result


def check(row, **values):
    key = "/".join(row[k] for k in ("stage", "panel", "group", "id", "arm", "attempt") if k in row)
    for field, want in values.items():
        got = row[field]
        ok = float(got) == want if isinstance(want, float) and got else got == str(want)
        require(ok, f"{key} {field}: expected {want!r}, got {got!r}")


def ledger(folder, cases):
    runs = defaultdict(list)
    frozen = index(folder, "initial", ("author", "id"), {
        (g, k)
        for k, case in cases.items()
        for g in AUTHORS[folder.name][MAIN.index(k if k in MAIN else case.parent) // 7]
    })
    for a in rows(folder, "attempts"):
        k, arm = a["id"], a["arm"]
        require(k in cases and arm in ARMS, f"unexpected submission {k}/{arm}")
        case = cases[k]
        block = MAIN.index(k if k in MAIN else case.parent) // 7
        author = AUTHORS[folder.name][block][ARMS.index(arm)]
        seq = runs[k, arm]
        if not seq:
            check(a, sha256=frozen[author, k]["sha256"])
        kind = "initial" if not seq else ("repair" if seq[-1]["ran"] == "0" else "edit")
        frames, total = int(a["frames"]), 7 if case.category == "motion" else 1
        require(0 <= frames <= total, f"{k}/{arm}: invalid frame count")
        ran = frames == total
        check(a, author=author, category=case.category, parent=case.parent, attempt=len(seq) + 1,
              kind=kind, ran=int(ran), entry=int(not seq and ran))
        require(0 <= float(a["Y"]) <= 255 if ran else a["Y"] == "", f"{k}/{arm}: invalid luminance")
        require(re.fullmatch("[0-9a-f]{64}", a["sha256"]), f"{k}/{arm}: invalid scene digest")
        # Failed attempts include an extra log slot for the frame that stopped the run.
        require(len(a["rgb_sha256"].split(",")) == frames + int(not ran), f"{k}/{arm}: frame log length")
        digests = a["rgb_sha256"].split(",")
        require(all(re.fullmatch("[0-9a-f]{64}", d) for d in digests[:frames])
                and (ran or not digests[-1]), f"{k}/{arm}: invalid RGB digest")
        require(not a["error"] or not ran, f"{k}/{arm}: error on successful attempt")
        seq.append(a)
    require(set(runs) == {(k, arm) for k in cases for arm in ARMS}, "incomplete submission ledger")
    for key, seq in runs.items():
        require(sum(a["kind"] == "edit" for a in seq) <= 1, f"{key}: too many visual revisions")
        for a in seq:
            check(a, final=int(a is seq[-1] and a["ran"] == "1"))
    return runs


def selected(seq, stage):
    # Never replace a failed endpoint with a successful repair or earlier render.
    a = seq[0] if stage == "entry" else seq[-1]
    return a if a["ran"] == "1" else None


def review(folder, cases, runs):
    held = index(folder, "held", ("stage", "id"), {(s, k) for s in PANELS for k in cases})
    ballots = index(folder, "votes", ("stage", "id", "panel"),
                    {(s, k, p) for s in PANELS for k in cases for p in PANELS[s]})
    votes = {}
    for (stage, k), row in held.items():
        case = cases[k]
        group = votes[stage, k] = [ballots[stage, k, p] for p in PANELS[stage]]
        sources = [k] if case.parent == "-" else [k, case.parent]
        complete = all(selected(runs[source, arm], stage) for source in sources for arm in ARMS)
        for v in group:
            check(v, category=case.category, parent=case.parent, named=case.named)
            left, pick = v["left"], v["pick"]
            require(left in ARMS and v["note"].strip(), f"{stage}/{k}: invalid side or missing note")
            require(pick in (("L", "R", "T") if complete else ("X",)), f"{stage}/{k}: invalid pick {pick}")
            right = "new" if left == "old" else "old"
            check(v, winner={"L": left, "R": right, "T": "tie", "X": "missing"}[pick])
        tally = Counter(v["winner"] for v in group)
        winner = next((w for w in tally if tally[w] >= 2), "tie")
        check(row, category=case.category, parent=case.parent, named=case.named, winner=winner,
              old_votes=tally["old"], new_votes=tally["new"], ties=tally["tie"], missing=tally["missing"])
        for arm in ARMS:
            p = arm + "_"
            seq = runs[k, arm]
            image = selected(seq, stage)
            ids = {p + "author": seq[0]["author"], p + "attempt": image["attempt"] if image else 0}
            for v in group:
                check(v, **ids)
                bits = v[p + "visible"]
                require(len(bits) == len(case.items) and set(bits) <= set("01"), f"{k}/{arm}: invalid bits")
                require(all(v[p + f] in ("0", "1", "2", "3", "4") for f in ("fit", "art")),
                        f"{k}/{arm}: invalid score")
                # Keep the edit's own ratings even when a missing parent voids the pairing.
                if not image:
                    check(v, **{p + "fit": 0, p + "art": 0, p + "visible": "0" * len(case.items)})
            scores = {p + f: round(mean(int(v[p + f]) for v in group), 4) if image else ""
                      for f in ("fit", "art")}
            counts = [col.count("1") for col in zip(*(v[p + "visible"] for v in group))]
            bits = "".join(str(int(n >= 2)) for n in counts)
            unseen = "；".join(item for item, bit in zip(case.items, bits) if bit == "0")
            check(row, **ids, **scores, **{
                p + "Y": image["Y"] if image else "", p + "first_ran": seq[0]["ran"],
                p + "ok": int(bool(image) and min(scores.values()) >= 3),
                p + "visible_votes": ",".join(map(str, counts)), p + "visible": bits,
                p + "visible_pass": int(not unseen), p + "unseen": unseen,
            })
    return held, votes


def sign_p(wins, losses):
    n = wins + losses
    tail = sum(math.comb(n, k) for k in range(min(wins, losses) + 1))
    return round(min(1.0, 2 * tail / (2 ** n)), 6)


def audit(folder, cases, groups):
    held, votes = review(folder, cases, ledger(folder, cases))
    stats = index(folder, "summary", ("stage", "group"), {(s, g) for s in PANELS for g in groups})
    net, no_drop = {}, False
    for (stage, group), summary in stats.items():
        part = [held[stage, k] for k in groups[group]]
        tally = Counter(r["winner"] for r in part)
        wins, losses = tally["new"], tally["old"]
        paired = [v for r in part if r["winner"] != "missing" for v in votes[stage, r["id"]]]
        check(summary, n=len(part), items=sum(len(cases[k].items) for k in groups[group]),
              new_wins=wins, old_wins=losses, ties=tally["tie"], missing=tally["missing"],
              sign_p=sign_p(wins, losses))
        for p in ("old_", "new_"):
            ys = [float(r[p + "Y"]) for r in part if r[p + "attempt"] != "0"]
            check(summary, **{
                p + "rendered": len(ys), p + "Y": round(mean(ys), 3) if ys else "",
                p + "unseen_items": sum(r[p + "visible"].count("0") for r in part),
                p + "unseen_ids": ",".join(r["id"] for r in part if r[p + "unseen"]),
            })
            for f in ("first_ran", "visible_pass", "ok"):
                check(summary, **{p + f: sum(int(r[p + f]) for r in part)})
            for f in ("fit", "art"):
                check(summary, **{p + f: round(mean(int(v[p + f]) for v in paired), 4) if paired else ""})
        if stage == "entry":
            net[group] = wins - losses
            if group == "standalone":
                no_drop = bool(paired) and all(
                    sum(int(v["new_" + f]) - int(v["old_" + f]) for v in paired) >= 0
                    for f in ("fit", "art"))
        print(folder.name, stage, group, f"paired {len(paired) // 3}/{len(part)}",
              "W/L/T/missing", wins, losses, tally["tie"], tally["missing"], "p", summary["sign_p"],
              "fit", summary["old_fit"], "->", summary["new_fit"],
              "art", summary["old_art"], "->", summary["new_art"])
    if folder.name == "amber":
        return net["standalone"] > 0 and net["architecture"] >= 0 and net["motion"] >= 0
    return net["standalone"] >= 4 and no_drop


def main():
    cases, groups = briefs()
    ordinary = audit(ROOT / "amber", cases, groups)
    low = audit(ROOT / "river", cases, groups)
    print("Audit OK. First-picture gates on 20 standalone briefs:")
    print("Ordinary (amber)", "PASS" if ordinary else "FAIL")
    print("Low (river)", "PASS" if low else "FAIL")


if __name__ == "__main__":
    main()

"""Regress the whole brass shot on the selected port. Keep all R6 grades, locks and films separate."""

import json
import shutil
import sys

from build_port import docs, scratch, sha, read, version

sys.path.insert(0, str(docs.parent))
key = "attic"

# The historical measurement and scoring bundles each have a different module
# named bench. Import them in separate processes just as the R6 executables do.
if sys.argv[1:] and sys.argv[1] in ("score", "--verify"):
    import score14 as score

    score.p = score.g.p = docs
    score.r = score.g.r = scratch
    score.g.references = score.references
    score.g.audit = score.audit
else:
    import run14 as driver
    from run14 import oldrun  # noqa: F401  used by candidate14

    driver.r = driver.b.r = scratch
    driver.p = driver.common.p = docs
    # common.r remains in R14 for the shared cooldown across both ports.
    driver.b.stock = scratch / "base"


def check():
    r6 = read(docs.parent / "frozen.json")
    r7 = read(docs / "frozen.json")
    for name in ("code", "features"):
        assert r6[name] == r7[name]
    assert all(sha(docs.parent / f) == h for f, h in r7["code"].items())
    assert read(docs / "candidate-build.json")["exe"] == r7["exe"]
    assert read(docs / "candidate-build.json")["head"] == read(docs / "base-build.json")["head"]


def film(which):
    check()
    assert not (docs / (key + {"new": "", "base": "-64", "truth": "-ref256"}[which] + ".json")).exists()
    ticket = driver.ticket
    driver.ticket = lambda task: ticket(version + "-" + task)
    try:
        if which == "base":
            driver.film(key)
        elif which == "truth":
            driver.reference(key)
        else:
            import deliver14

            # Give the unmodified delivery driver a private readout directory
            # with the exact B code plus its separate port executable manifest.
            dest = scratch / "candidate-docs"
            dest.mkdir()
            for f in read(docs / "frozen.json")["code"]:
                shutil.copy(docs.parent / f, dest / f)
            for f in ("candidate-build.json", "frozen.json"):
                shutil.copy(docs / f, dest / f)
            deliver14.p = dest
            deliver14.r, deliver14.ticket = scratch, driver.ticket
            deliver14.film(key)
            for ext in (".mp4", ".json"):
                (dest / (key + ext)).rename(docs / (key + ext))
    finally:
        driver.ticket = ticket


def offline(verify):
    check()
    import observed14
    import retries14

    score.g.score(key, verify)
    for tag in (key + "-64", key):
        observed14.measure(tag, verify)
    score.g.store("retries.csv", retries14.audit(key), verify)
    from review14 import slow, details

    receipt = docs / (key + "-review.json")
    if not verify:
        record = slow(key, details(key))
        receipt.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    record = read(receipt)
    assert sha(docs / record["movie"]) == record["sha"]
    assert all(sha(docs / i["file"]) == i["sha"] for i in record["stills"])
    for tag in ("attic-64", "attic", "attic-ref256"):
        for row in score.read(tag)["locks"]:
            score.lock(row)
            assert row["task"].startswith(f"R14-{version}-")
    print(version, "brass checked", score.read("attic-review")["probe"])


if __name__ == "__main__":
    assert set(sys.argv[1:]) <= {"new", "truth", "base"} or set(sys.argv[1:]) <= {"score", "--verify"}
    for task in sys.argv[1:]:
        if task in ("score", "--verify"):
            offline(task == "--verify")
        else:
            film(task)

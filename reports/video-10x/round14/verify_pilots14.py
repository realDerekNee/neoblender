"""Reproduce the A/B diagnostic rows and path counts from the actual development renders."""

import json
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED
from pathlib import Path
import sys
from score14 import p, q, g, r, read, counts13, references, keys
import compare_dev
import match14


def main(verify):
    blob = p / "pilot-groups.zip"
    tmp = blob.with_suffix(".zip.partial")
    create = not blob.is_file()
    assert not (create and verify)
    with (
        TemporaryDirectory(dir=p, prefix=".check-") as folder,
        ZipFile(tmp if create else blob, "w" if create else "r", compression=ZIP_DEFLATED) as z,
    ):
        root = Path(folder)
        for tag in ("pilotA", "pilotB"):
            data = read(tag + "-tests")
            assert data["exe"] == read(tag + "-build")["exe"]
            for item in data["cases"]:
                rel = f"{tag}-tests/{item['k']}-{item['first']}"
                base = root / rel
                base.mkdir(parents=True)
                for file in ("group.mp4", "jobs.json"):
                    name = rel + "/" + file
                    if create:
                        z.writestr(name, (r / name).read_bytes())
                    (base / file).write_bytes(z.read(name))
                assert q.sha(base / "group.mp4") == item["sha"]
                jobs = json.loads((base / "jobs.json").read_text())
                assert len(jobs) == item["attempts"]
                last = jobs[-1]
                paths = counts13.check(last["counters"], last["result"])
                assert paths["matched"] and paths["total"] == last["paths"] == item["total"]
        if (p / "matched.csv").exists():
            match14.r = compare_dev.r = root
            rows = []
            for k in keys:
                references(k, True)
                ref = root / (k + "-ref256")
                ref.mkdir()
                for j in range(4):
                    with ZipFile(p / f"{k}-truth-{j}.zip") as bundle:
                        for i in g.ids[5 * j : 5 * j + 5]:
                            name = f"{i:03}.png"
                            (ref / name).write_bytes(bundle.read(name))
                for tag in ("pilotA", "pilotB"):
                    rows.extend(match14.paired(tag, k))
            assert len(rows) == 48
            g.store("matched.csv", rows, True)
        elif verify:
            raise AssertionError("pilot comparison table still pending")
        print("validated", len(z.namelist()) // 2, "encoded groups and with them the observed path totals")
    if create:
        tmp.rename(blob)


if __name__ == "__main__":
    main("--verify" in sys.argv)

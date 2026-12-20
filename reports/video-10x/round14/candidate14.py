"""Dispatch dense-prefix and sparse-suffix temporal rendering. No CPU fallback."""

import counts13
from __main__ import oldrun
import bench as b


def render(fd, folder, d, first, exe, rows, count=20):
    for idx in range(3):
        name = folder / f"take-{idx}.rgba"
        row, lines = oldrun(
            fd,
            [exe, d, "1920", "1080", "64", "temporal", str(first), str(count), name],
            name.with_suffix(".log"),
        )
        success = (
            not row["code"] and row["result"]["frames"] == count and name.stat().st_size == count * b.N
        )
        row.update(
            first=first, finished=count if success else 0, source=name.name, counters=counts13.parse(lines)
        )
        rows.append(row)
        if success:
            a = row["result"]
            assert a["keys"] == a["motion"] == count and a["prefix"] == 2 and a["detail"] == 64
            assert a["observed"] and not a["repairs"] and a["guide"] > 0 and a["filter"] == "metal-nn", a
            row["verified"] = counts13.check(row["counters"], a)
            row["paths"] = row["verified"]["total"]
            assert row["verified"]["matched"]
            b.save(folder / "jobs.json", rows)
            return [(name, i) for i in range(count)]
        b.save(folder / "jobs.json", rows)
        if any("unavailable temporal path" in s or "program_source:" in s for s in lines):
            raise RuntimeError(lines[-5:])
        if name.exists():
            name.unlink()
    raise RuntimeError((first, rows[-1]["errors"]))

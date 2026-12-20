"""Rejudge a fixed list of snapshots, reject duplicate demos and mixed renderer builds.

Input CSV columns: name, after, optional before and optional sha256 (.blend).
The before column is only for comparisons with identical inputs. An absent
result stays in the manifest and denominator. The saved float panels are
independently rechecked by check_report before writing the summary.
"""

import argparse
import csv
import hashlib
import json
import zipfile
from pathlib import Path

import check_report
from PIL import Image, ImageDraw, ImageFont
from round4 import measure, pack, preview, read, sheets, table


def panels(out, key, pairs):
    for start in range(0, len(pairs), 6):
        page = pairs[start : start + 6]
        canvas = Image.new("RGB", (1440, 88 + len(page) * 222), "#111923")
        draw = ImageDraw.Draw(canvas)

        def label(x, y, msg, size=17, fill="#cfdce8", draw=draw):
            font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", size)
            draw.text((x, y), msg, font=font, fill=fill)

        label(24, 15, "Matched inputs    /    linear RGB    /    Cycles 42 & 83    /    Neo 117", 20)
        for i, name in enumerate(("Cycles mean", "Before port", "After port", "Absolute error x5")):
            label(191 + i * 312, 55, name)
        for j, ((ref, x, alt, _), (before, old), (after, new)) in enumerate(page):
            y = 86 + 222 * j
            if j % 2:
                draw.rectangle((0, y, canvas.width, y + 220), fill="#18212e")
            label(22, y + 42, after["name"], 15)
            label(22, y + 75, f"{after['spp']} spp", 15)
            label(22, y + 113, after["size"], 15)
            for i, plane in enumerate(((ref + alt) / 2, old[1], x, new[3])):
                src = preview(plane)
                scale = min(292 / src.width, 152 / src.height)
                w, h = max(1, round(src.width * scale)), max(1, round(src.height * scale))
                left = 191 + 312 * i
                canvas.paste(
                    src.resize((w, h), Image.Resampling.LANCZOS), (left + (292 - w) // 2, y + 82 - h // 2)
                )
                if i in (1, 2):
                    row = (before, after)[i - 1]
                    label(
                        left + 5,
                        y + 171,
                        f"Mean {row['energy_pct']:+.3f}%    Ratio {row['ratio']:.4f}",
                        16,
                        "#85e2bf" if row["passed"] else "#ffac87",
                    )
        canvas.save(out / f"{key}-paired-{start // 6 + 1}.png")


def write(out, key, entries, tag="neo"):
    out.mkdir(exist_ok=True, parents=True)
    records, both, counts = [], [], []
    names, sources, builds, prior = set(), set(), set(), set()
    archive = key + "-pixels.zip"
    with zipfile.ZipFile(out / archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=2) as z:
        for line in entries:
            name = line["name"]
            if not name or name in names or Path(name).name != name or name in (".", ".."):
                raise ValueError(f"bad or repeated label {name}")
            names.add(name)
            after = Path(line["after"])
            source = line.get("sha256", "")
            if source:
                if (
                    source in sources
                    or len(source) != 64
                    or read(after / "source.json").get("sha256") != source
                ):
                    raise ValueError(f"unknown or duplicated source {name}")
                sources.add(source)
            record = {"name": name, "sha256": source, "passed": False, "status": "missing"}
            counts.append(record)
            if not (after / (tag + "-0.aov")).exists():
                continue
            row, buf = measure(after, name, tag)
            builds.add(row["binary_sha256"])
            records.append((row, buf))
            pack(z, name, after, tag)
            record.update(
                passed=row["passed"], status="measured", energy_pct=row["energy_pct"], ratio=row["ratio"]
            )
            if not line.get("before"):
                continue
            before = Path(line["before"])
            old, panels_before = measure(before, name, tag)
            prior.add(old["binary_sha256"])
            for f in ("scene.json", "reference.json", "cycles42.npy", "cycles83.npy"):
                with (before / f).open("rb") as a, (after / f).open("rb") as b:
                    if (
                        hashlib.file_digest(a, "sha256").digest()
                        != hashlib.file_digest(b, "sha256").digest()
                    ):
                        raise ValueError(f"{name} mismatched {f}")
            pack(z, "before/" + name, before, tag)
            both.append((buf, (old, panels_before), (row, buf)))
            record.update(
                before_energy_pct=old["energy_pct"],
                before_ratio=old["ratio"],
                delta_pp=row["energy_pct"] - old["energy_pct"],
                before_passed=old["passed"],
            )
    if len(builds) != 1 or "" in builds or len(prior) > 1 or "" in prior:
        raise ValueError(f"missing or mixed executables {builds}, {prior}")
    table([r for r, _ in records], out, key)
    sheets(out, key, f"{key}    /    {sum(r['passed'] for r, _ in records)} of {len(counts)}", records)
    check_report.check(out, archive, key + ".csv", tag)
    if both:
        panels(out, key, both)
        table(
            [dict(pair[1][0], name="before/" + pair[1][0]["name"]) for pair in both], out, key + "-before"
        )
        check_report.check(out, archive, key + "-before.csv", tag)
    report = {
        "expected": len(counts),
        "measured": len(records),
        "passed": sum(r["passed"] for r in counts),
        "binary": sorted(builds),
        "before_binary": sorted(prior),
        "paired": len(both),
    }
    print(key, report)
    (out / (key + "-status.json")).write_text(json.dumps({**report, "cases": counts}, indent=2) + "\n")
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--key", default="demos")
    parser.add_argument("--tag", choices=["neo", "frame"], default="neo")
    args = parser.parse_args()
    with args.csv.open() as stream:
        write(args.out, args.key, csv.DictReader(stream), args.tag)

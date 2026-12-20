"""Package and independently validate the R7 regression, apart from the timed films."""

import csv, sys, json, hashlib, math, subprocess as sp
from pathlib import Path
from verify9 import passed, frames, sites

timed, final = "5930565601fc", "16c9824e5781"
modes = ("product", "physics")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def text(src, dest):
    # Preserve actual numbers and scores, standardize line endings in the Git report.
    dest.write_text("\n".join(x.rstrip() for x in src.read_text().splitlines()).rstrip() + "\n")


def package(proof):
    from review9 import native, dump

    base = Path("target/vol9")
    out = proof / "r7"
    out.mkdir(exist_ok=True)
    hashes = {}
    for rev, engine in [(timed, "formal"), (final, "complete-r7")]:
        archive = base / ("accept-" + rev)
        folder = out / rev
        folder.mkdir(exist_ok=True)
        text(archive / "manifest.json", folder / "manifest.json")
        for filename in ["checks", "needle", "summary", "cycles", "energy"]:
            name = filename + ".csv"
            text(archive / ("probe-0-" + rev) / name, folder / name)
        binary = base / engine
        exe = next(binary.glob("neoblender_render-*"))
        hashes[rev] = dict(
            commit=sp.check_output(["git", "rev-parse", rev], text=True).strip(),
            render_sources=(binary / "source").read_text().strip(),
            volume_frames=digest(binary / "volume_frames"),
            library_tests=digest(exe),
        )
    (out / "binaries.json").write_text(json.dumps(hashes, indent=2) + "\n")
    for name in (
        "sheet.csv",
        "volume.csv",
        "negative-control.csv",
        "cross.csv",
        "unclamped.csv",
        "cross.json",
        "unclamped.json",
        "negative-control.json",
        "pictures.csv",
        "detail.csv",
        "totals.csv",
        "deltas.csv",
        "glints.csv",
    ):
        text(base / "after-r7" / name, out / name)
    # Keep the post-port scores separate so they can never enter the timing sweep.
    rows = []
    for tier in read(out / "totals.csv"):
        folder = base / tier["tag"] / "study" / tier["scene"]
        rows.extend(native(folder, tier["scene"]))
    dump(out / "scores.csv", rows)
    for name in ("normal-tests.log", "metal-tests.log", "furnace.log"):
        text(base / "complete-r7" / name, out / name)
    for name in ("slots.log", "post24.csv", "repeat24.csv"):
        text(base / name, out / name)


def relative_percent(rows):
    a, b = (math.fsum(float(r[k]) for r in rows) for k in ("volume", "audit"))
    return round(100 * (a / b - 1), 8)


def verify(proof):
    out = proof / "r7"
    hashes = json.loads((out / "binaries.json").read_text())
    build = json.loads((proof / "build.json").read_text())
    assert hashes[timed]["volume_frames"] == build["binary"]
    assert hashes[timed]["render_sources"] == build["source"]
    spatial_failures = {}
    for rev in (timed, final):
        folder = out / rev
        (manifest,) = json.loads((folder / "manifest.json").read_text())
        assert manifest["revision"] == hashes[rev]["commit"] and manifest["adapter"] == "native-r7"
        summary = read(folder / "summary.csv")
        assert sorted(r["profile"] for r in summary) == sorted(modes)
        for m in modes:
            chosen = next(r for r in summary if r["profile"] == m)
            for sheet, expected in [("checks", 45), ("needle", 6)]:
                g = [r for r in read(folder / (sheet + ".csv")) if r["run"] == m]
                assert len(g) == len(set(r["check"] for r in g)) == expected
                assert all(r["passed"] == "True" and math.isfinite(float(r["value"])) for r in g)
                if sheet == "checks":
                    assert {"coat", "roughglass", "glass", "metal", "grazing", "mirror"} <= {
                        r["check"] for r in g
                    }
            rows = [r for r in read(folder / "cycles.csv") if r["profile"] == m]
            assert len(rows) == len({r["case"] for r in rows}) == 9 and all(
                r["passed"] == "True" for r in rows
            )
            missing = [r["case"] for r in rows if r["spatial_passed"] != "True"]
            spatial_failures[rev, m] = set(missing)
            if rev == final:
                assert not spatial_failures[rev, m] - spatial_failures[timed, m]
            assert int(chosen["spatial"]) == 9 - len(missing)
            assert int(chosen["common"]) == 45 and int(chosen["stress"]) == 6
            assert (chosen["passed"] == "True") == (not missing)
            print(rev, m, "45/45, 6/6, means 9/9, spatial", chosen["spatial"], "/ 9, failed", missing)
    for f, count in [("normal-tests", 192), ("metal-tests", 3), ("furnace", 9)]:
        s = (out / (f + ".log")).read_text()
        assert f"test result: ok. {count} passed; 0 failed" in s
        print(f, count, "passed")
    sheet = read(out / "sheet.csv")
    assert [int(r["sheet_hits"]) for r in sheet] == [11, 12, 13]
    assert all(r["r6"] == r["complete"] for r in sheet) and sheet[1]["partial"] != sheet[1]["complete"]
    volumes = read(out / "volume.csv")
    assert [int(r["bounces"]) for r in volumes] == [0, 1, 3]
    for v in volumes:
        assert max(abs(float(v[k]) - float(v["cpu"])) for k in ["fused", "complete"]) < 1e-5
    assert all(abs(float(r["partial"]) - float(r["cpu"])) < 1e-5 for r in volumes)
    negative = read(out / "negative-control.csv")
    assert len(negative) == len(volumes)
    for orig, r in zip(volumes, negative):
        assert all(orig[k] == r[k] for k in orig)
    assert abs(float(negative[-1]["audit_old"]) - float(negative[-1]["audit_fixed"])) > 0.01
    assert abs(float(negative[0]["audit_old"]) - float(negative[0]["audit_fixed"])) < 1e-5
    print(
        "Original audit negative control, scatter=3",
        negative[-1]["audit_old"],
        "->",
        negative[-1]["audit_fixed"],
    )
    cross = read(out / "cross.csv")
    assert len({r["seed"] for r in cross}) == len(cross) == 16
    assert all(s["seed"] != "233" and float(s["audit"]) > 0 and float(s["volume"]) > 0 for s in cross)
    print(
        "CPU paired comparison (3 volume bounces) over 16 fresh seeds, signed percent",
        relative_percent(cross),
    )
    control = read(out / "unclamped.csv")
    assert [r["seed"] for r in cross] == [r["seed"] for r in control]
    x, y = [json.loads((out / f"{k}.json").read_text()) for k in ("unclamped", "cross")]
    assert {s["seed"] for s in control} == set(x["cases"])
    for c in x["cases"].values():
        assert c["cycles"].pop("sample_clamp_indirect") == 0.0
    assert x == y
    print(
        "Same seeds without indirect clamp, signed percent",
        relative_percent(control),
    )
    print("R7 bounds: sheet 11/12/13 matches R6, volume 0/1/3 matches CPU")
    source = {(r["scene"], r["frame"]): r for r in read(proof / "accepted.csv") if r["engine"] == "neo"}
    pictures = read(out / "pictures.csv")
    assert len(pictures) == len(source) == 39 and {(r["scene"], r["frame"]) for r in pictures} == set(source)
    scores = read(out / "scores.csv")
    scored = {(r["scene"], r["frame"]): r for r in scores}
    assert len(scored) == len(scores) == 39 and scored.keys() == source.keys()
    baseline = {
        (r["scene"], r["frame"]): r
        for r in read(proof / "frames.csv")
        if (r["scene"], r["frame"]) in source and r["tag"] == source[r["scene"], r["frame"]]["tag"]
    }
    for r in pictures:
        key = r["scene"], r["frame"]
        score, original = scored[key], baseline[key]
        assert score["build"] == hashes[final]["render_sources"] and score["tag"] == r["after"]
        assert score["file_sha"] == r["after_sha"] and score["target_sha"] == source[key]["reference"]
        assert score["margin_detail"] == r["detail_after"] and score["matches"] == r["hits_after"]
        for field in ("minimum", "max_spp", "middle", "receiver", "ref_glints", "repeatable"):
            assert score[field] == original[field], (key, field)
        for field in original:
            if field.startswith("floor_"):
                assert score[field] == original[field], (key, field)
        match = source[r["scene"], r["frame"]]
        assert match["sha256"] == r["before_sha"] and match["tag"] == r["before"]
        assert r["numeric"] == score["numeric"] == "True" and r["local"] == score["local"] != "False"
        assert 0 <= int(r["changed"]) <= 1920 * 1080 and 0 <= int(r["max_error"]) <= 1
        assert 0 <= float(r["error_mean"]) <= float(r["max_error"])
    totals = read(out / "totals.csv")
    assert len(totals) == 3 and all(x["tested"] == "13" and x["passed"] == "True" for x in totals)
    assert {r["scene"] for r in totals} == {"perfume", "phone", "stage"}
    for tier in totals:
        scene = tier["scene"]
        group = {i: scored[scene, str(i)] for i in frames}
        assert passed((scene, tier["tag"]), group)
        assert math.isclose(sum(float(row["seconds"]) for row in group.values()), float(tier["seconds"]))
        if scene == "perfume":
            for field, name in [("matches", "hits"), ("glints", "glints"), ("repeat_matches", "repeat")]:
                assert sum(int(group[i][field]) for i in sites) == int(tier[name])
    print(
        "39/39 main frames, RGB pixels changed",
        sum(int(r["changed"]) for r in pictures),
        "identical files",
        sum(r["before_sha"] == r["after_sha"] for r in pictures),
    )
    detail = read(out / "detail.csv")
    assert len(detail) == len({(r["test"], r["image"]) for r in detail}) == 75
    assert sum(r["test"] == "glass1792" for r in detail) == 3
    # Keep strict file equality as a separate finding, including the exact
    # failing row count. This verifier checks the report, not determinism.
    deltas = read(out / "deltas.csv")
    assert len(deltas) == 210
    hashes = {(r["before"], r["after"]) for r in deltas}
    for row in detail:
        a, b = row["before_sha"], row["after_sha"]
        assert (a, b) in hashes and (a == b) == (row["identical"] == "True")
    successes = sum(r["identical"] == "True" for r in detail)
    print(
        "Extra byte equality check",
        "PASS" if successes == len(detail) else "FAIL",
        successes,
        "/",
        len(detail),
    )
    for r in deltas:
        assert math.isfinite(float(r["mean_abs"])) and 0 <= float(r["mean_abs"]) <= float(r["max_abs"])
        assert (r["before"] == r["after"]) == (int(r["changed_components"]) == 0)
    glints = read(out / "glints.csv")
    assert len(glints) == 3 and all(
        r["tested"] == r["numeric"] == "3" and r["detail_ok"] == "True" for r in glints
    )
    print("Detail check, glints, hits", [(r["tag"], r["glints"], r["hits"]) for r in glints])
    print("Rechecked the fixed gates independently from the file equality diagnostic.")


if __name__ == "__main__":
    assert __debug__ and sys.argv[2:] in ([], ["--package"])
    proof = Path(sys.argv[1])
    if "--package" in sys.argv:
        package(proof)
    verify(proof)

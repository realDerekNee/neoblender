"""Preserve small, lossless evidence. Do not copy environment snapshots,
working trees, build caches or executable files to the delivery folder."""

from run12 import *
from intervals import load, save
import numpy as np
import gzip

out = folder / "proof"


def sheets():
    packed = {}
    for z in load(out / "sheet.csv"):
        name = "single-" + "-".join(z[k] for k in ("build", "device", "mode", "cap"))
        source = root / name / (z["mirror"] + "-" + z["alpha"] + ".aov")
        data = np.fromfile(source, "<f4", offset=8, count=24 * 24 * 3).reshape(
            24, 24, 3
        )
        assert abs(data[6:18, 6:18].mean(dtype=float) - float(z["neo"])) < 1e-10
        packed[name + "-" + source.stem] = data
    np.savez_compressed(out / "single.npz", **packed)


def preserve(inputs):
    archived = out / "events"
    archived.mkdir(exist_ok=True)
    for label in inputs:
        d = root / label
        files = sorted(d.glob("n-*.events.csv"))
        if not files:
            raise FileNotFoundError(label)
        dest = archived / label
        dest.mkdir(exist_ok=True)
        for path in files:
            p = dest / (path.name + ".gz")
            if not p.exists():
                with path.open("rb") as source, gzip.open(
                    p, "xb", compresslevel=3
                ) as target:
                    shutil.copyfileobj(source, target)
            assert gzip.decompress(p.read_bytes()) == path.read_bytes()


def audit_films():
    # Keep just the 32-bit records used to check the reported comparisons.
    src = root / "accept"
    probes = sorted((out / "audit").glob("probe-*"))
    if not probes:
        return
    packed = {}
    for probe in probes:
        for line in (probe / "film-hashes.txt").read_text().splitlines():
            digest, relative = line.split()
            path = src / probe.name / relative
            assert sha(path) == digest and (path.parent / "verified").exists()
            packed[relative] = np.fromfile(path, "<f4")
    for path in sorted((src / "cycles").glob("*/*.f32")):
        packed[path.relative_to(src).as_posix()] = np.fromfile(path, "<f4")
    assert len(packed) == 156 * 2 + 54
    np.savez_compressed(out / "audit" / "films.npz", **packed)


def records():
    rows = []
    for path in sorted(bins.iterdir()):
        if not (path / "hashes").exists():
            continue
        hashes = [z.split()[0] for z in (path / "uncommitted").read_text().splitlines()]
        assert len(hashes) >= 2 and len(set(hashes)) == 1
        digest = sha(path / "test-core")
        checks = {
            f: h
            for h, f in (z.split() for z in (path / "hashes").read_text().splitlines())
        }
        assert checks["test-core"] == digest and all(
            sha(path / f) == h for f, h in checks.items()
        )
        rows.append(
            dict(
                build=path.name,
                head=(path / "rev").read_text().strip(),
                crates=(path / "crates").read_text().strip(),
                crates_diff_sha256=hashes[0],
                test_core_sha256=digest,
            )
        )
    save(out / "builds.csv", rows)
    for path in (root / "slots.log", proof / "leases.jsonl"):
        shutil.copyfile(path, out / path.name)
    checks = out / "checks"
    checks.mkdir(exist_ok=True)
    for f in proof.glob("*.out"):
        if "test result: ok." in f.read_text():
            shutil.copyfile(f, checks / f.name)
    for f in (
        "verify12.py",
        "intervals.py",
        "visual_check.py",
        "replicates.py",
        "matched_passes.py",
        "trace_effect.py",
    ):
        dest = folder / "reproduce" / f
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(u / f, dest)


def manifest():
    dest = folder / "SHA256SUMS"
    with dest.open("w") as m:
        for f in sorted(folder.rglob("*")):
            if f.is_file() and f != dest and f.name != ".DS_Store":
                assert not f.is_symlink()
                print(sha(f), f.relative_to(folder).as_posix(), sep="  ", file=m)


if __name__ == "__main__":
    if sys.argv[1] == "close":
        audit_films()
        records()
        manifest()
    else:
        sheets()
        preserve(sys.argv[1:])

"""Run the port's unmodified scorer and matched profiles with the Mac mini's shared FIFO."""

import csv
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

from build_port import docs, git, read, revision, root, save, scratch, version

audit = {"R7": "6f0fa3971b24639197d113a023c416af53563826", "R8": "7dedd70a57a8295872cbf741f9ca73fc87abd803"}[
    version
]
files = (
    "accept.py",
    "fixtures.py",
    "build.py",
    "profiles.py",
    "run.py",
    "score.py",
    "heads.txt",
    "adapter.py",
    "probe.rs",
    "closure.rs",
    "paired_cycles.py",
)
outputs = ("checks.csv", "cycles.csv", "energy.csv", "needle.csv", "summary.csv")
tools = scratch / "suite" / "bench/physics"
dest = scratch / "accept"
record = docs / "physics"


def install():
    tools.mkdir(parents=True, exist_ok=True)
    for name in files:
        (tools / name).write_bytes(git("show", audit + ":bench/physics/" + name))
    # Cycles references are CPU-only. Only this exact Blender command is allowed here.
    (tools / "lock.sh").write_text(
        '#!/bin/sh\nset -eu\ntest "$1" = /Applications/Blender.app/Contents/MacOS/Blender\n'
        'test "$2" = --background\ntest "$3" = --factory-startup\nexec "$@"\n'
    )


def evaluate(probe):
    if not probe:
        install()
        record.mkdir(exist_ok=True)
    sys.path.insert(0, str(tools))
    import accept

    if probe:
        accept.execute(sys.argv[2], Path(sys.argv[3]), ["physics", "product", "control"], parent_lease=True)
        return
    sys.path.insert(0, str(docs.parent))
    import run14

    run14.common.p = docs

    def metal(binary, folder, modes, dark, mirror):
        assert modes == ["physics", "product", "control"] and not dark and not mirror
        os.environ["NB_BENCH_LOCK"] = str(run14.b.lock_path)
        with run14.ticket(version + "-audit") as (fd, receipt):
            sp.run(
                [sys.executable, Path(__file__).resolve(), "probe", binary, folder.resolve()]
                + (["--r8"] if version == "R8" else []),
                pass_fds=(fd,),
                check=True,
                timeout=220,
            )
        save(record / "lease.json", receipt)

    accept.execute = metal
    for mode in ("physics", "product", "control"):
        assert not accept.plan(mode).get("metal", False)
    sys.argv[1:] = ["--repo", str(root), "--ref", revision(), "--out", str(dest), "--profile", "both"]
    code = accept.main()
    save(record / "run.json", dict(audit=audit, exit_code=code))
    export()
    verify()


def export():
    (manifest,) = read(dest / "manifest.json")
    shutil.copy(dest / "manifest.json", record)
    for name in outputs:
        shutil.copy(dest / manifest["binary"] / name, record)
    with ZipFile(record / "evidence.zip", "x", compression=ZIP_DEFLATED, compresslevel=7) as z:
        for path in sorted(dest.rglob("*")):
            if path.is_file() and path.suffix != ".csv":
                z.write(path, path.relative_to(scratch))
        for name in files:
            z.write(tools / name, "bench/physics/" + name)


def table(name):
    with (record / name).open() as handle:
        return list(csv.DictReader(handle))


def verify():
    scratch.mkdir(parents=True, exist_ok=True)
    lease = read(record / "lease.json")
    assert lease["exclusive"] and 0 < lease["wall"] < 240 and lease["task"] == f"R14-{version}-audit"
    with TemporaryDirectory(dir=scratch) as tmp:
        folder = Path(tmp)
        with ZipFile(record / "evidence.zip") as z:
            z.extractall(folder)
        output = folder / "accept"
        assert (record / "manifest.json").read_bytes() == (output / "manifest.json").read_bytes()
        (m,) = read(record / "manifest.json")
        assert m["adapter"] == "native-r7" and m["profiles"] == ["physics", "product"]
        if (docs / "base-build.json").exists():
            assert m["revision"] == read(docs / "base-build.json")["head"]
        binary = output / m["binary"]
        assert not list(binary.glob("*.csv"))
        result = sp.run(
            [sys.executable, folder / "bench/physics/accept.py", "--out", output, "--score"], cwd=folder
        )
        assert (
            result.returncode
            == read(record / "run.json")["exit_code"]
            == int(any(r["passed"] != "True" for r in table("summary.csv")))
        )
        for name in outputs:
            assert (binary / name).read_bytes() == (record / name).read_bytes()
    furnace = set(
        "diffuse gray dielectric coat metal mirror glass roughglass matched clamp1 clamp100 grazing".split()
    )
    for mode in ("physics", "product"):
        for name, n in (("checks.csv", 45), ("needle.csv", 6)):
            rows = [r for r in table(name) if r["run"] == mode]
            assert len(rows) == len({r["check"] for r in rows}) == n
            for r in rows:
                assert (abs(float(r["value"])) <= float(r["limit"])) == (r["passed"] == "True")
            if n == 45:
                white = [r for r in rows if r["check"] in furnace]
                assert len(white) == len(furnace)
                print(
                    mode,
                    "white furnace including clamp+grazing",
                    sum(r["passed"] == "True" for r in white),
                    "of",
                    len(white),
                    "worst",
                    max(white, key=lambda r: abs(float(r["value"]))),
                )
            print(mode, name, sum(r["passed"] == "True" for r in rows), "of", n)


if __name__ == "__main__":
    if sys.argv[1] == "--verify":
        verify()
    else:
        assert sys.argv[1] in ("probe", "run")
        evaluate(sys.argv[1] == "probe")

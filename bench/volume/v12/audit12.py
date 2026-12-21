"""Fresh Metal checks of committed business revisions only, never timed.
Read the archived R10 Cycles data only after validation against the pinned
R8 fixture definitions. Generate and build everything else in R12 scratch.
"""

from guard12 import *
from run12 import folder
import subprocess as sp

ref = "b1ff966b73d0b47ed43966928be39abc9fda28c0"
src = root / "audit"
here = src / "bench" / "physics"
output = root / "accept"
archived = prev / "target/vol10/accept-02d49d05aa3d/cycles"
keep = folder / "proof/audit"


def git(*args):
    return sp.check_output(["git", "-C", prev, *args])


def prepare():
    here.mkdir(parents=True, exist_ok=True)
    for f in (
        "build.py",
        "accept.py",
        "fixtures.py",
        "profiles.py",
        "adapter.py",
        "score.py",
        "run.py",
        "probe.rs",
        "closure.rs",
        "heads.txt",
    ):
        data = git("show", ref + ":bench/physics/" + f)
        if f == "build.py":
            data = data.replace(b"'-j','5'", b"'-j','2'")
        fp = here / f
        if not fp.exists():
            fp.write_bytes(data)
        assert fp.read_bytes() == data
    sys.path.insert(0, str(here))
    import accept

    os.chdir(prev)
    return accept


def compile_rev(a, revision):
    name = "probe-" + revision[:12]
    manifest = output / (name + ".json")
    output.mkdir(exist_ok=True)
    if not manifest.exists():
        assert git("merge-base", "--is-ancestor", revision, "HEAD") == b""
        os.chdir(src)
        try:
            adapter = a.compile_probe(name, revision=revision, source_repo=prev)
        finally:
            os.chdir(prev)
        assert adapter == "native-r7"
        rec = dict(
            binary=name,
            ref=revision,
            revision=revision,
            adapter=adapter,
            dark=False,
            mirror=False,
            profiles=["physics", "product"],
            fixture=ref,
            probe_sha256=sha(src / ".audit" / name),
        )
        manifest.write_text(json.dumps(rec, indent=2) + "\n")
    rec = json.loads(manifest.read_text())
    assert rec["revision"] == revision and rec["probe_sha256"] == sha(
        src / ".audit" / name
    )
    return rec


def audit(a, versions):
    from profiles import FLAGS, cases, plan

    if not (output / "cycles").exists():
        shutil.copytree(archived, output / "cycles")
    jobs = None
    for n in range(9):
        if jobs == []:
            break
        try:
            with ticket(f"r8-{os.getpid()}-{n}", 134) as run:
                start = time.monotonic()
                if jobs is None:
                    records = [compile_rev(a, v) for v in versions]
                    jobs = []
                    for mode in ("physics", "product", "control"):
                        assert json.loads(
                            (output / "cycles" / mode / "plan.json").read_text()
                        ) == json.loads(json.dumps(plan(mode)))
                        for r in records:
                            tag = r["binary"]
                            dest = output / tag / mode / tag
                            if not (dest / "verified").exists():
                                jobs.append((r, mode, dest))
                while jobs and time.monotonic() - start < 87:
                    r, mode, d = jobs[0]
                    name = r["binary"]
                    d.mkdir(parents=True, exist_ok=False)
                    meta = a.build()
                    meta["cases"] = cases()
                    for item in meta["cases"].values():
                        item["denoise"] = False
                    e = dict(NB_RENDER_CORE="1", NB_WAVEFRONT="1")
                    e.update(
                        {
                            "NB_" + v.split("=")[0]: v.split("=")[1]
                            for v in FLAGS[mode].split()
                        }
                    )
                    (d / "settings.json").write_text(json.dumps(e))
                    (d / "inputs.json").write_text(json.dumps(meta))
                    (d / "revision.txt").write_text(r["revision"] + "\n")
                    run(
                        name + "-" + mode,
                        [src / ".audit" / name, d / "inputs.json", d, "metal"],
                        d / "data.jsonl",
                        d / "run.log",
                        e,
                        limit=45,
                    )
                    log = (d / "run.log").read_text()
                    assert "Metal retry" not in log and "unavailable" not in log
                    a.check_run(d)
                    (d / "verified").write_text("ok")
                    jobs.pop(0)
        except RuntimeError as exc:
            if not isinstance(exc.args[0], tuple) or exc.args[0][1] != 75:
                raise
            jobs[0][2].rename(root / f"rejected-audit-{os.getpid()}-{n}")
    assert not jobs
    for rec in records:
        a.report(output, rec)
        name = rec["binary"]
        dest = keep / name
        dest.mkdir(parents=True, exist_ok=True)
        for f in (output / name).glob("*.csv"):
            (dest / f.name).write_text(f.read_text())
        shutil.copyfile(output / (name + ".json"), dest / "manifest.json")
        proofrows = []
        for path in sorted((output / name).glob("*/*/*.f32")):
            proofrows.append(f"{sha(path)}  {path.relative_to(output/name)}")
        (dest / "film-hashes.txt").write_text("\n".join(proofrows) + "\n")


if __name__ == "__main__":
    assert git("branch", "--show-current").strip() == b"explore/volume-light"
    a = prepare()
    versions = [
        git("rev-parse", v + "^{commit}").decode().strip() for v in sys.argv[2:]
    ]
    assert versions
    if sys.argv[1] == "run":
        audit(a, versions)
        sys.exit(0)
    recs = []
    for v in versions:
        if not (output / ("probe-" + v[:12] + ".json")).exists():
            # Build scripts can invalidate a neighbour's quiet run. Serialize
            # this short, two-worker offline build too. No timed observations.
            with ticket("build-audit-" + v[:12], 112):
                recs.append(compile_rev(a, v))
        else:
            recs.append(compile_rev(a, v))

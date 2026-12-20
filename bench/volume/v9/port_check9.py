"""Read-only trial of the transport changes, without combining benchmark builds."""

from pathlib import Path
from tempfile import TemporaryDirectory
from subprocess import check_output, run
import json, ast, hashlib, sys


def audit(output, old="69fae4f", src="e5532ad", header="ff7e308"):
    def git(*args):
        return check_output(["git", *args])

    def resolve(ref):
        return git("rev-parse", ref + "^{commit}").decode().strip()

    results = {"base": resolve(old), "audit": resolve(src), "volume": resolve(header), "files": {}}
    with TemporaryDirectory(dir=output.parent) as folder:
        a, b, c = [Path(folder) / n for n in ("volume", "base", "audit")]
        for name in (
            git("diff", "--name-only", old, src, "--", "crates", "neoblender_bridge").decode().splitlines()
        ):
            c.write_bytes(git("show", src + ":" + name))
            before = run(["git", "show", old + ":" + name], capture_output=True)
            if before.returncode:
                assert not git("ls-tree", header, "--", name)
                results["files"][name] = {"new": True, "conflicts": 0}
                continue
            a.write_bytes(git("show", header + ":" + name))
            b.write_bytes(before.stdout)
            m = run(["git", "merge-file", "--diff3", "-p", str(a), str(b), str(c)], capture_output=True)
            assert 0 <= m.returncode < 127
            results["files"][name] = {"new": False, "conflicts": m.returncode}
    code = git("show", src + ":neoblender_bridge/cycles_settings.py").decode()
    properties = next(
        ast.literal_eval(x.value)
        for x in ast.parse(code).body
        if isinstance(x, ast.Assign) and x.targets[0].id == "PROPERTIES"
    )
    results["matching_fields"] = {}
    for name, saved in json.loads(Path("target/vol8/saved.json").read_text()).items():
        assert hashlib.sha256(Path(saved["path"]).read_bytes()).hexdigest() == saved["sha256"]
        results["matching_fields"][name] = {k: saved["cycles"][k] for k in properties}
    print(len(properties), "fields in", len(results["matching_fields"]), "saved captures")
    print(sum(f["conflicts"] for f in results["files"].values()), "textual conflicts")
    output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    audit(Path(sys.argv[1]))

"""Bundle reproducible inputs and linear films, without binaries, caches or arbitrary console logs."""
import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

SETS = ("pairs", "walk", "hold", "hold-walk", "regression", "reduced", "extra", "noise", "retest", "common-split")
EXTRAS = {"run.log", "revision.txt", "reference.sha", "done"}
LOGS = ("pairs", "extend", "walk", "hold", "regression", "reduce", "proof", "noise", "retest", "glass", "versus", "r2-new",
        "tests-split", "gtests2", "cli-complete", "python-tests")


def package(root, output, sets=SETS, logs=LOGS):
    checks=[]
    def add(z,file):
        key=file.relative_to(root).as_posix()
        data=file.read_bytes()
        z.writestr(key,data)
        checks.append(hashlib.sha256(data).hexdigest()+"  "+key+"\n")
    with ZipFile(output,"x",compression=ZIP_DEFLATED,compresslevel=3) as bundle:
        for group in sets:
            folder=root/group
            if not folder.is_dir():
                raise ValueError(group)
            for file in sorted(folder.rglob("*")):
                if (file.is_file() and not file.is_symlink() and
                        (file.name in EXTRAS or file.suffix in (".json",".jsonl",".f32",".hdr",".csv"))):
                    add(bundle,file)
        for name in logs:
            add(bundle,root/(name+".log"))
        bundle.writestr("SHA256SUMS","".join(checks))
    with ZipFile(output,"r") as bundle:
        # Re-read the actual compressed members, including Zip CRC checks.
        lines=bundle.read("SHA256SUMS").decode("ascii").splitlines()
        if len(lines)+1!=len(set(bundle.namelist())) or len(lines)+1!=len(bundle.namelist()):
            raise ValueError("missing or duplicate member")
        for row in lines:
            expected,key=row.split("  ",1)
            if hashlib.sha256(bundle.read(key)).hexdigest()!=expected:
                raise ValueError(key)
    print(len(lines),"files including",sum(c.endswith(".f32\n") for c in checks),"linear RGB films")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--r2", action="store_true")
    args=p.parse_args()
    if args.r2:
        sets = ("previous", "open", "hold", "independent", "closeup", "pilot", "interfaces", "common-shortgap",
                "followup", "reduced", "port-pairs", "confirmed", "boundary", "coat-tail", "flux", "facet", "cpu-facet")
        logs = ("main2", "previous2", "calibrate2", "followup", "independent", "independent2", "closeup",
                "test-balanced", "test-final", "rust-unit", "metalcheck-shortgap", "confirmed", "boundary", "flux")
        package(args.root, args.output, sets, logs)
    else:
        package(args.root, args.output)

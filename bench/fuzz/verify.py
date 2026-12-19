"""Offline verification of an extracted R1 bundle. No GPU or Blender invocation."""
import argparse
from pathlib import Path

from paired import collect, digest, HERE, accept
from summarize import main as summarize
from evidence import data
from fixtures_fuzz import check_regressions
from fuzz_figures import CAPTIONS
import retest


def verify_digest(base):
    entries=(base/"SHA256SUMS").read_text().splitlines()
    names=set()
    for line in entries:
        expected,key=line.split("  ",1)
        path=(base/key).resolve()
        if not path.is_relative_to(base.resolve()) or key in names or digest(path)!=expected:
            raise ValueError(f"invalid evidence entry {key}")
        names.add(key)
    print(len(entries),"verified file hashes")


def verify(base,out):
    if (base/"SHA256SUMS").exists():
        verify_digest(base)
    for name,sss,count,label in (("pairs","walk",10000,"screen"),("hold","hold-walk",192,"holdout")):
        args=argparse.Namespace(random=base/name,sss=base/sss,expect=count,out=out/label,
                                before="before",after="split",quick=False,relocated=True)
        summarize(args)
    revisions=data(out/"screen","revisions")
    if revisions!=data(out/"holdout","revisions"):
        raise ValueError("different renderers")
    for name in ("noise","reduced","extra","regression"):
        folder=base/name
        if (folder/"reference.sha").read_text()!=digest(HERE/"reference.py"):
            raise ValueError(f"reference {name}")
        src=data(folder,"recipes")
        for binary in (["before","fixed","revised","split"] if name=="noise" else ["before","split"]):
            if binary in revisions and data(folder/binary,"source")!=revisions[binary]:
                raise ValueError(f"probe {name}/{binary}")
            scored=collect(folder,src,binary,save=False,relocated=True)
            if scored!=data(folder/binary,"scores"):
                raise ValueError(f"score {name}/{binary}")
        if name=="regression":
            check_regressions(scored,CAPTIONS)
        if name=="noise":
            # These are explicit passing regression tests. glass_front and
            # other unresolved cases remain visible in high.csv.
            required=["alloy","alloy_white","glass_back","r144","r199"]
            check_regressions({k:scored[k] for k in required},required)
    for binary in ("before","split"):
        if data(base/"retest"/binary,"source") != revisions[binary]:
            raise ValueError("different retest renderer")
    retest.main(argparse.Namespace(source=base/"pairs",out=base/"retest",csv=out/"retest.csv",check=True))
    common=base/"common-split"
    rec=data(common,"manifest")[0]
    if rec["revision"]!=revisions["split"]["commit"]:
        raise ValueError("wrong common revision")
    # Use a separate writable copy for the original report writer.
    import shutil
    dest=out/"common"
    shutil.copytree(common,dest,dirs_exist_ok=True)
    passed=accept.report(dest,rec)
    print("R2 full gate:", "PASS" if passed else "FAIL")
    print("Reproduced the recorded metrics. Consistency does not imply passing all gates.")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("base",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    verify(args.base,args.out)

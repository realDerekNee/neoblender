"""Check R8 and R9 source parity at the transmission support guard in every port."""
import csv
import json
import re
from pathlib import Path

from prepare import git

HERE=Path(__file__).resolve().parent
PATH="crates/neoblender-render/src/metal_pt.metal"
R9={"fuzz-vs-cycles":"9536ff2de708c64cb764219a4c589afef4f9a85a",
    "material-nodes":"b2de03632385db98410ee6c32498b44a1a9befc2"}


def check(revision):
    metal=git("show",f"{revision}:{PATH}").decode().splitlines()
    hits=[(i,expr) for i,expr in enumerate(metal,1)
          if re.search(r"chi\s*\*\s*cho\s*>=",expr) and "is_trans" in expr]
    (line,expr),=hits
    return line, "!directional" in expr


def audit():
    rows=[]
    for item in json.loads((HERE.parent/"r8/measurements/manifest.json").read_text()):
        old=item["port"]
        branch=item["line"]
        new=R9.get(branch,old)
        if new!=old:
            assert git("rev-parse",new+"^").decode().strip()==old
        before,ok=check(old)
        after,final=check(new)
        rows.append(dict(line=branch,r8=old,before_line=before,guard_before=ok,
                         r9=new,after_line=after,guard_after=final))
    assert len({r["line"] for r in rows})==13
    assert [r["line"] for r in rows if not r["guard_before"]]==["fuzz-vs-cycles"]
    assert all(r["guard_after"] for r in rows)
    with (HERE/"measurements/ports.csv").open("w") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("13 ports verified")


if __name__=="__main__":
    audit()

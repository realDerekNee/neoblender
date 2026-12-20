"""Bind late report-only tips to measured render trees without double-counting any samples."""
import sys
from drive import OUTPUT, git, dump
from compare import js
from revision import record


def lineage(name,measured,tip,baseline=None):
    key=git("rev-parse","--verify",measured+"^{commit}")[:12]
    actual=js(OUTPUT/key/"build.json")
    tip=git("rev-parse","--verify",tip+"^{commit}")
    start=actual["commit"]
    tree=record(start)["objects"]
    assert actual["objects"]==tree
    base=git("merge-base",tip,baseline or "origin/explore/renderer-integrated")
    newer=git("diff","--name-only",start,tip).splitlines()
    commits=git("log","--format=%H %s","--reverse",base+".."+tip).splitlines()
    affected=git("diff","--name-only",base,tip,"--","crates","bench","Cargo.lock","Cargo.toml").splitlines()
    same=record(tip)["objects"]==tree
    if not same:
        raise ValueError("Render inputs changed. Remeasure "+tip)
    out=OUTPUT/"lineage.json"
    data=js(out) if out.exists() else {}
    data[name]=dict(tip=tip,measured=start,base=base,render_inputs_match_base=tree==record(base)["objects"],
                    render_inputs_match_measured=same,intervening_files=newer,branch_commits=commits,
                    branch_build_and_bench_changes=affected)
    dump(out,data)
    print(name,tip[:12],base[:12],key,len(newer),len(affected))


if __name__=="__main__":
    if not __debug__: raise RuntimeError("assertions required")
    lineage(*sys.argv[1:])

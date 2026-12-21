"""Mechanical-only check if integration decides to defer the glass roulette change."""
from stack import FREEZE,G,M,E,git,save,os,U
import tempfile
def apply_sequence(order):
    with tempfile.TemporaryDirectory(dir=U) as td:
        e=dict(os.environ,GIT_INDEX_FILE=td+"/idx")
        git("read-tree",FREEZE,env=e)
        for sha in order:
            delta=git("diff","--binary",sha+"^",sha,"--",data=None)
            git("apply","--cached","--check","-",env=e,data=delta)
            git("apply","--cached","-",env=e,data=delta)
        return git("write-tree","--missing-ok",env=e).decode().strip()
def run():
    seq=git("rev-list","--reverse",FREEZE+".."+G).decode().split()
    patch=git("rev-list","--reverse",FREEZE+"..d97613966dc6b37ad2f67b1f4fbffafd80f6fd4b").decode().split()
    assert len(seq)==8 and seq[1].startswith("e89f5b49") and len(patch)==2
    rows=[]
    for k in (seq,seq[:1]+seq[2:]):
        front=apply_sequence(patch+k)
        back=apply_sequence(k+patch)
        assert front==back
        rows.append(dict(stages=k,patch=patch,full_tree=front,orders=["first","last"]))
    save(E/"apply-check.json",rows)
    for v in rows:print(len(v["stages"]),v["full_tree"])
if __name__=="__main__":run()

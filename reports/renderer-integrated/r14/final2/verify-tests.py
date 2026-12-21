from pathlib import Path
import re,csv,json,hashlib
root=Path(__file__).resolve().parent
def read(k):return (root/k).read_text()
def lines(k):return list(csv.DictReader((root/k).open()))
workspace=read("workspace.log")
scores=[list(map(int,r)) for r in re.findall(r'test result: \S+ (\d+) passed; (\d+) failed; (\d+) ignored;',workspace)]
passed,failed,ignored=map(sum,zip(*scores))
assert (passed,failed,ignored)==(741,1,53)
assert 'GPU window diverges from the CPU window: 36.8 dB' in workspace
keys=set(re.findall(r'^test (\S+) \.\.\. ignored',workspace,re.M))
supplement={}
for k in sorted(keys):
    logs=[]
    for log in ("bvh-timing","clear-0","clear-1","cpu-pre","color","core-animation",
                "directional","dump","fog-strict","metal-correctness","network-test",
                "strict","terminal-strict-0","terminal-strict-1","vol-probe","volume-window",
                "branch-window","wasm-timing","furnace"):
        body=read(log+".log")
        if "test "+k+" ..." in body and "test result: ok." in body and "test result: FAILED" not in body:
            if not re.search(r"test "+re.escape(k)+r" \.\.\. ignored",body):
                logs.append(log+".log")
    assert logs,k
    supplement[k]=" ".join(logs)
assert len(supplement)==ignored
probe=json.loads(read("post-r10/receipt.json"))
assert probe["head"]==read("base.txt").strip()
gates={}
for device in ["cpu","metal"]:
    for profile in ["product","physics"]:
        for name,count in [("common",45),("needle",6)]:
            stage=device+"-"+profile+"-"+name
            records=lines("post-r10/"+stage+".csv")
            assert len({r["check"] for r in records})==len(records)==count
            assert all(r["passed"]=="True" for r in records)
            gates[stage]=count
assert "SYNTHETIC_POST_OK" in read("synthetic.log") and "SYNTHETIC_METAL_OK" in read("synthetic.log")
for file in ["python-final","python-volume9-recheck","compat-tests","delivery-tests"]:
    assert "FAILED (" not in read(file+".log") and "\nOK" in read(file+".log")
with (root/"supplements.csv").open("w",newline="") as f:
    w=csv.writer(f,lineterminator="\n")
    w.writerow(("test","successful_supplement"))
    w.writerows(supplement.items())
result=dict(freeze=read("freeze.txt").strip(),source=probe["head"],passed=passed,failed=failed,
            ignored=ignored,supplemented=len(supplement),gates=gates)
(root/"tests.json").write_text(json.dumps(result,indent=2)+"\n")
print(result)

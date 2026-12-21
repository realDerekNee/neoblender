"""One explicitly selected, isolated bridge comparison. Render and shader binaries unchanged."""
from edit19 import *
def bridge(s):
    key='        self.noisy_guides = bool(job.get("uniform"))'
    s=rep(s,key,'''        if job.get("noisy_only") and job.get("uniform"):
            raise ValueError("fixed-budget comparison cannot enable adaptive sampling")
        self.noisy_guides = bool(job.get("uniform") or job.get("noisy_only"))''')
    return rep(s,'            env["NB_INSTANCED_NOISE"] = str(NOISE_TARGET)','''            if job.get("uniform"):
                env["NB_INSTANCED_NOISE"] = str(NOISE_TARGET)''')
edit('candidate','guideFast',{'bench/huge/live_film.py':bridge})
src={x['name']:x['tree'] for x in csv.DictReader((r/'stages.csv').open())}
assert not git('diff','--name-only',src['candidate'],src['guideFast'],'--','crates','Cargo.toml','Cargo.lock')
import json
m=json.loads((w/'bin/candidate/build.json').read_text())
b=w/'bin/guideFast'
b.mkdir(exist_ok=True)
for k,digest in m['sha256'].items():
    q=w/'bin/candidate'/k
    assert hashlib.sha256(q.read_bytes()).hexdigest()==digest
    if not (b/k).is_file():os.link(q,b/k)
    assert (b/k).samefile(q)
m.update(stage='guideFast',tree=src['guideFast'],binary_from=src['candidate'],recompiled=False)
(b/'build.json').write_text(json.dumps(m,indent=2)+'\n')
shutil.copyfile(b/'build.json',r/'builds/guideFast.json')

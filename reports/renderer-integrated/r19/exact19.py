"""Isolate the exact-guide diff on the measured tree. Never promote or time an opted-in tree."""
from edit19 import *
src='crates/neoblender-render/src/oidn.rs'
commit=git('rev-parse','e07d71f8').decode().strip()
parent=git('rev-parse',commit+'^').decode().strip()
assert parent.startswith('7bf87cd3') and git('diff','--name-only',parent,commit).decode().splitlines()==[src]
stages={x['name']:x['tree'] for x in csv.DictReader((r/'stages.csv').open())}
def apply(text):
    diff=git('diff',parent,commit,'--',src)
    with tempfile.TemporaryDirectory(dir=w) as tmp:
        env=dict(os.environ,GIT_INDEX_FILE=tmp+'/candidate')
        git('read-tree',stages['candidate'],env=env)
        git('apply','--check','--cached','-',env=env,data=diff)
        git('apply','--cached','-',env=env,data=diff)
        out=git('show',':'+src,env=env).decode()
        assert 'denoise_camera_film(' in out and 'STILL_EXACT_GUIDES' in out
        # The extra camera film method is the sole allowed delta from the new upstream file.
        def separate(body):
            head,extra=body.split('/// A resident instance film supplies',1)
            camera,tail=extra.split('/// Select the high-quality clean-guide network',1)
            return head+'/// Select the high-quality clean-guide network'+tail,camera
        for v,expected in [(text,parent),(out,commit)]:
            assert separate(v)[0]==git('show',expected+':'+src).decode()
        assert separate(text)[1]==separate(out)[1] and 'run(&mut d, false' in separate(out)[1]
        return out
edit('candidate','exactOff',{src:apply})

"""Retain R20 per-lamp eligibility and bounce. Overlay the independent R19 density diagnostic."""
from prepare20 import *
import re
def source(f):
    def transform(current):
        assert git('diff','--quiet',table()['prior'], '1c1f9b58','--',f)==b''
        with tempfile.TemporaryDirectory(dir=w) as tmp:
            paths=[Path(tmp)/v for v in ('new','base','density')]
            for path,k in zip(paths,('candidate','prior','oldDensity')):
                path.write_bytes(git('show',table()[k]+':'+f))
            assert paths[0].read_text()==current
            x=sp.run(['git','merge-file','-p','--diff3',*paths],capture_output=True)
            s=x.stdout.decode()
            if f.endswith('.rs'):
                assert x.returncode==0 and 'flat_analytic_mass' in s
                return s
            assert x.returncode==2
            blocks=re.findall(r'(?ms)^<<<<<<< [^\n]+\n(.*?)^\|\|\|\|\|\|\| [^\n]+\n(.*?)^=======\n(.*?)^>>>>>>> [^\n]+\n',s)
            assert len(blocks)==2
            for n,(latest,base,add) in enumerate(blocks):
                marker=f'<<<<<<< {paths[0]}\n{latest}||||||| {paths[1]}\n{base}=======\n{add}>>>>>>> {paths[2]}\n'
                if n==0:
                    assert add==rep(base,'referencePdf;uint','referencePdf,ratio;uint')
                    assert 'uint bounce=' in latest
                    replacement=rep(latest,'referencePdf;uint','referencePdf,ratio;uint')
                else:
                    assert 'NB_LAMP_POLICY' in latest and 'NB_FLAT_LAMP_MASS' in add and not base
                    replacement=latest+add
                s=rep(s,marker,replacement)
            assert '<<<<<<<' not in s and s.count('v.ratio=1.f;')==1
            return s
    return transform
files=['crates/neoblender-render/src/huge/instanced.'+suffix for suffix in ['metal','rs']]
edit('candidate','density',{f:source(f) for f in files})

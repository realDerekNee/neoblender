"""Three-way carry of only the R18 sampling density correction onto the new instance shader."""
from edit19 import *
def port(file):
    def change(before):
        with tempfile.TemporaryDirectory(dir=w) as td:
            paths=[Path(td)/s for s in ('current','base','proposed')]
            blobs=[before.encode(),*[git('show',rev+':'+file) for rev in ('17a1ed98','fe82470d')]]
            for value,p in zip(blobs,paths):p.write_bytes(value)
            x=sp.run(['git','merge-file','-p','--diff3',*paths],capture_output=True)
            result=x.stdout.decode()
            if x.returncode==1 and file.endswith('.metal'):
                first='#ifdef NB_FIXED_LAMP_COUNT\n    count=NB_FIXED_LAMP_COUNT;\n#endif\n'
                last='    v.ratio=1.f;\n'
                marker=f'<<<<<<< {paths[0]}\n{first}||||||| {paths[1]}\n=======\n{last}>>>>>>> {paths[2]}\n'
                return rep(result,marker,first+last)
            if x.returncode==2 and file.endswith('.rs'):
                import re
                blocks=re.findall(r'(?ms)^<<<<<<< [^\n]+\n(.*?)^\|\|\|\|\|\|\| [^\n]+\n(.*?)^=======\n(.*?)^>>>>>>> [^\n]+\n',result)
                assert len(blocks)==2
                for n,(cur,ancestor,addition) in enumerate(blocks):
                    marker=f'<<<<<<< {paths[0]}\n{cur}||||||| {paths[1]}\n{ancestor}=======\n{addition}>>>>>>> {paths[2]}\n'
                    if n==0:
                        assert ancestor=='' and 'noise_target' in cur and 'let flat_nee' in addition
                        result=rep(result,marker,cur+addition)
                    else:
                        field='    report["flat_analytic_mass"] = json!(if flat_nee { lamp_mass } else { 0. });\n'
                        assert 'wave_bands_per_group' in cur and addition.replace(field,'')==ancestor
                        result=rep(result,marker,cur+field)
                assert not any(i in result for i in ['<<<<<<<','>>>>>>>'])
                return result
            if x.returncode:
                import re
                print(file,x.returncode)
                for block in re.findall('<<<<<<<.*?>>>>>>>[^\\n]+',result,re.S):print(block[:850])
                raise RuntimeError('resolve required')
            return result
    return change
paths=['crates/neoblender-render/src/huge/instanced.'+k for k in ('metal','rs')]
edit('candidate','density',{f:port(f) for f in paths})

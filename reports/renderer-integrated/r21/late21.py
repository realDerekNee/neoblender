"""Freeze later proposals without replacing the main sampling / per-scene identities."""
from chain21 import *
from resolve21 import resolve
if __name__=='__main__':
    snapshots=[]
    for short,tip in [('speed','e1604112'),('scenes','535ac6ec'),('scenes-hard','7d92a852')]:
        b='explore/lagging-'+short
        old=frozen[b]['sha']
        tip=rev(tip)
        assert rev(tip+'^')==old
        git('merge-base','--is-ancestor',tip,'origin/'+b)
        snapshots.append([b,old,tip,git('show','-s','--format=%s',tip).decode().strip()])
        frozen[b]=dict(prior=old,sha=tip,new_unique=1)
    write('late-refs.csv',['branch','prior','sha','subject'],snapshots)
    parent=lineage('sp','speed','candidate','none')
    assert parent=='candidate'
    parent=lineage('sc','scenes',parent,'none')
    assert parent=='sc535ac6'
    tip=rev('7d92a852')
    changes={}
    dest=w/'resolution'
    dest.mkdir(exist_ok=True)
    for i,path in enumerate(git('diff','--name-only',tip+'^',tip,'--','crates','bench').decode().splitlines()):
        sides=[]
        for name,key in [('ours',table()[parent]),('base',tip+'^'),('theirs',tip)]:
            f=dest/f'{i}-{name}'
            f.write_bytes(git('show',key+':'+path) if git('ls-tree',key,'--',path) else b'')
            sides.append(str(f))
        p=sp.run(['git','merge-file','-p','--diff3','-L','integrated','-L','base','-L','studio',*sides],capture_output=True)
        assert 0<=p.returncode<128
        print(i,path,p.returncode)
        (dest/f'{i}-auto').write_bytes(p.stdout)
        changes[path]=resolve(i,p.stdout.decode())
    assert not any('<<<<<<< integrated' in text for text in changes.values())
    path='bench/integrated/test_integration.py'
    host=git('show',table()[parent]+':'+path).decode()
    changes[path]=rep(host,'        self.assertIn("FC_FOG_MODE [[function_constant(18)]]", metal)',"""        self.assertIn("FC_FOG_VARIANT [[function_constant(18)]]", metal)
        self.assertIn("FC_FOG_MODE = FC_RIG_FOG ? 1u : FC_FOG_VARIANT", metal)
        self.assertIn("let fog_mode = variant & 3;", host)
        self.assertIn("if variant == RIG_FOG", host)
        self.assertIn("self.wf_rig[bank].get_or_init", host)""")
    edit(parent,'hard7d92a8',{p:lambda s,text=t:text for p,t in changes.items()})
    records.append(['hard',tip,parent,'hard7d92a8','three-way R4',len(changes)])
    parent='hard7d92a8'
    assert parent=='hard7d92a8'
    write('late-chain.csv',['track','commit','parent','stage','code_id','files'],records)
    print(parent,table()[parent])

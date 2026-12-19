"""Recheck the former single-view false acceptance on development material only."""
from common12 import b, p, r, master
import audit11
import json,sys

# Exclude every main/extra scoring pair. Include the old single check as an ablation.
times=(5,45,89,111,156,205,234)

def challenge(version):
    exe=r/version
    b.stock=exe
    d=r.parent/'r10/flacon'
    root=r/('sentinel-'+version)
    root.mkdir()
    rows={}
    with master('multi-time-development-'+version) as (fd,meter):
        for i in times:
            folder=root/str(i)
            folder.mkdir()
            out=folder/'candidate.rgba'
            row=rows[i]={}
            job,lines=b.run(fd,[exe,d,"1920","1080","4","roll","0","240",out],folder/'proposal.log',NB_ANIM_TRANSPORT="16,queue1", NB_ANIM_SHOT_SPAN=f"{i},1",NB_ANIM_TRANSPORT_TIMINGS="1",NB_ANIM_TRANSPORT_RIGID="1", NB_ANIM_TRANSPORT_RETRY="1")
            row['job']=job
            if job['code'] or out.stat().st_size!=b.N:
                row['veto']=['incomplete']
            else:
                report=next(json.loads(x[10:]) for x in lines if x.startswith('transport '))
                assert [x['frame'] for x in report['outputs']]==[i]
                row['transport']=report
                audit11.WITNESS=i
                row['veto']=audit11.witness(fd,d,folder,{i:(out,0)},row)
                row['sha']=b.digest(out)
            print(i,row['veto'],str(row.get('witness'))[:400],flush=True)
            b.save(root/'progress.json',rows)
    b.save(p/('sentinel-'+version+'.json'),dict(meter=meter,exe=b.digest(exe),rows=rows))

if __name__=='__main__':
    challenge(sys.argv[1])

"""Recompute published gates. Check patch context in temporary per-revision indexes."""
import os,io,subprocess as sp,csv,statistics,re
from build import refs,work
def save(name,rows):
    with (work/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def show(name,p):
    return sp.check_output(['git','show',refs[name]+':'+p],text=True)
def table(name,p):
    return list(csv.DictReader(io.StringIO(show(name,p))))
def compare(a,b):
    return all(float(a[k])>=float(b[k]) for k in ['psnr','ssim','edge_db'])
def ledger():
    file='reports/renderer-core/round36/'
    c='renderer-core'
    rows=table(c,file+'shared.csv')
    controls=table(c,'reports/renderer-core/round26/controls.csv')
    base=table(c,file+'speed.csv')
    speed=[]
    for s in sorted({t['scene'] for t in rows}):
        x=[t for t in rows if t['scene']==s]
        target=next(t for t in base if t['scene']==s and t['engine']=='target')
        classic,cyc=[next(t for t in controls if t['scene']==s and t['engine']==engine) for engine in ['classic','cycles']]
        med=statistics.median(float(t['ms']) for t in x)
        speed.append(dict(scene=s,n=len(x),vs_target=sum(compare(t,target) for t in x),
            vs_actual_classic=sum(compare(t,classic) for t in x),vs_actual_cycles=sum(compare(t,cyc) for t in x),
            ms=med,classic=float(classic['ms'])/med,cycles=float(cyc['ms'])/med,max_outlier=max(int(t['outliers']) for t in x)))
    save('core-gates.csv',speed)
    data=table('video-10x','reports/video-10x/round10/delivery.csv')
    for r in data:
        r['ratio']=float(r['base'])/float(r['wall'])
        r['roi_change_pct']=100*(float(r['gate_new_roi'])/float(r['gate_base_roi'])-1)
        for k in ['main','extra']:
            r[k+'_check']=all(float(r[k+'_new_'+m])>=float(r[k+'_base_'+m])-margin for m,margin in [('psnr',.30),('ssim',.003)]) and float(r[k+'_new_tmae'])<=1.1*float(r[k+'_base_tmae'])
    save('video-gates.csv',data)
    blind=[r for r in data if r['blind']=='True']
    print('blind',sum(float(r['base']) for r in blind)/sum(float(r['wall']) for r in blind))
def index():
    src='crates/neoblender-render/src/'
    lines=[]
    checks=[]
    for name,sha in refs.items():
        for filename,clauses in [('pathtracer.rs',dict(lens='let focal_m =',closure='fn build_closure',compensation='let em = .*energy_multiplier',halfway='let hu = if is_trans',fog='if .*?!t_geo.is_finite',clamp='s > CLAMP_INDIRECT',blur='let blur_pdf =')),
           ('metal_pt.metal',dict(halfway='hu = is_trans',compensation='float3 em = .*energy_multiplier',fog='if .*?!isfinite\\(t_geo\\)',clamp='s > .*CLAMP_INDIRECT|inline float3 add_clamped',blur='float blur_pdf ='))]:
            text=show(name,src+filename).splitlines()
            for key,expr in clauses.items():
                numbers=[i for i,t in enumerate(text,1) if re.search(expr,t)]
                lines.append(dict(branch=name,sha=sha,file=src+filename,logic=key,lines=' '.join(map(str,numbers))))
        env=dict(os.environ,GIT_INDEX_FILE=str(work.resolve()/'testindex'))
        sp.run(['git','read-tree',sha],env=env,check=True)
        for fix in ['ff2dbc7','92781ca','bb17d29']:
            patch=sp.check_output(['git','diff',fix+'^',fix,'--','crates'])
            result=sp.run(['git','apply','--cached','--check','-'],env=env,input=patch,capture_output=True)
            checks.append(dict(branch=name,sha=sha,fix=fix,clean=result.returncode==0,reason=result.stderr.decode().strip().replace('\n',' ')))
    save('source-lines.csv',lines);save('patch-context.csv',checks)
if __name__=='__main__':
    ledger()
    index()

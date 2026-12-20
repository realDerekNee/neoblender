from pathlib import Path
import subprocess as sp,sys,re,json,hashlib
from difflib import SequenceMatcher
i=int(sys.argv[1])
o=Path('../../neoblender-renderer/integrated/r12')
ts=Path('.integrate')/f'resolve12-{i}'
p=o/f'conflicts-{i}'
def g(*args):return sp.check_output(['git',*args],text=True).strip()
assert g('branch','--show-current')=='explore/renderer-integrated'
assert g('rev-parse','MERGE_HEAD')==(o/'refs.txt').read_text().splitlines()[i-1].split()[1]
files=json.loads((p/'blocks.json').read_text())
output={}
for j,(f,rows) in enumerate(files.items()):
    path=Path(f)
    current=(ts/f'{j}.ours').read_text()
    assert current==g('show','HEAD:'+f).strip()+'\n' or current.strip()==g('show','HEAD:'+f)
    s=(ts/f'{j}.res').read_text()
    if i==3 and j==0:
        s=re.sub(r'^<<<<<<< current\n.*?^=======\n(.*?)^>>>>>>> line\n',r'\1',s,flags=re.S|re.M)
        s=s.replace('&& !sharp_caustics(P) && P.transport.inv_blur>0.f;', '&& (P.transport.directional || !sharp_caustics(P)) && P.transport.inv_blur>0.f;')
        for a in ['            cl.directional=P.transport.directional!=0u;\n            cl.caustics=3u;', '            cl.directional=FC_HAS_VOLUME;cl.caustics=3u;']:
            assert s.count(a)==1
            s=s.replace(a,'#if !NB_REF\n'+a.replace('cl.directional','cl.DIR_FIELD')+'\n#endif')
        s=s.replace('cl.directional','use_directional(cl)').replace('cl.DIR_FIELD','cl.directional')
    if i==3 and j==2:
        s=s.replace('fn exit_layer(c: &Closure, kind: LobeKind, wo: [f32; 3]) -> f32 {\n    if !reciprocal_bsdf()', 'fn exit_layer(c: &Closure, kind: LobeKind, wo: [f32; 3]) -> f32 {\n    if c.directional || !reciprocal_bsdf()')

    if i==4 and j==1:
        def video(m):
            return m[1].replace('prefix == 0','!observation').replace('if prefix > 0 || anim_adaptive','if observation || anim_adaptive')
        s=re.sub(r'^<<<<<<< current\n(.*?)^=======\n(.*?)^>>>>>>> line\n',video,s,flags=re.S|re.M)

    if i==5:
        def vol(m):
            a,b=m.groups()
            if j==0:return a+b
            if j==2:return a
            if j==4:return b
            if j==6:return (a+'    }\n\n    #[test]\n'+b) if 'fn forward_' in a else b
            if j==7:return b+a[a.index('    # The scene'):].replace('if getattr(scene, "cycles", None) is not None:', 'if not external_blends and not scene_dict.get("cycles") and getattr(scene, "cycles", None) is not None:')
            raise AssertionError(j)
        s=re.sub(r'^<<<<<<< current\n(.*?)^=======\n(.*?)^>>>>>>> line\n',vol,s,flags=re.S|re.M)
    # ADAPT
    assert not re.search(r'^(?:<<<<<<<|>>>>>>>|=======$)',s,re.M),f
    original=(p/f'{j}.orig').read_text()
    matches=list(re.finditer(r'^<<<<<<< .*?\n(.*?)^=======\n(.*?)^>>>>>>> .*?\n',original,re.S|re.M))
    assert len(matches)==len(rows)
    for row,m in zip(rows,matches):
        a,b=m.groups()
        hit=lambda x:bool(x.strip()) and x in s
        code=a
        if hit(a): decision='保留集成实现'
        elif hit(b):decision='采用来线实现';code=b
        elif not b.strip():decision='保留集成接口和来线增量'
        elif not a.strip():decision='沿用集成版现有实现，未重复添加'
        else:decision='按共同 R7 基线合并两侧增量'
        if i==3 and j==2 and row['id']==1:decision='方向性玻璃离散事件跳过出射层二次衰减，与 Metal 保持一致'
        label=next((x.strip() for x in (code or b).splitlines() if x.strip() and not x.strip().startswith(('//','}',')','#endif','{'))),'配置边界')
        row.update(resolution=decision+'。'+label[:97],file_sha256=hashlib.sha256(s.encode()).hexdigest())
    output[path]=s
for path,s in output.items():path.write_text(s)
(p/'resolution.json').write_text(json.dumps(files,ensure_ascii=False,indent=2)+'\n')
if files:sp.run(['git','add','--sparse','--',*files],check=True)

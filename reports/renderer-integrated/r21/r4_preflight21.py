"""Check R4 mini packet and construct inputs offline. Never launches Blender or the GPU benchmark."""
from pathlib import Path
import hashlib,os,sys,json,tempfile,zipfile,subprocess as sp,csv,re
r=Path(__file__).resolve().parent
w=Path('.integrate/rr21').resolve()
stage='hard7d92a8'
tree=json.loads((r/'builds'/(stage+'.json')).read_text())
src=w/'bridges'/stage/'bench/integrated'
sys.path.insert(0,str(src))
import volume_camera as vc
from release_policy import NOISE_TARGET
from scene_profile import flag
def sha(b):return hashlib.sha256(b).hexdigest()
def render_file(f):return sp.check_output(['git','show',tree['tree']+':crates/neoblender-render/src/'+f])
def bytes_of(f):return sp.check_output(['git','show',tree['tree']+':bench/integrated/'+f])
def test_file(k):return json.loads((r/'evidence/volumeOnce'/k).read_text())
for f in ['volume_camera.py','release_policy.py','scene_profile.py','volume-windows.json']:
    assert (src/f).read_bytes()==bytes_of(f)
pack=r.parents[2]/'.neoblender-context/studio-r4/R4-mini.zip'
with zipfile.ZipFile(pack) as z:
    raw={k.removeprefix('R4-mini/'):z.read(k) for k in z.namelist()}
plan=json.loads(raw['data/plan.json'])
assert plan==json.loads((src/'volume-windows.json').read_text())==json.loads((r/'volume-windows.json').read_text())
assert plan['seeds']==[42,17431,7927] and plan['cycles_spp']==1024
assert plan['reference']=={'seed':9941,'spp':4096} and len(plan['windows'])==6
assert sha(raw['data/035.nb'])==plan['source_sha256']
assert raw['scene.json']==(r/'evidence/volumeOnce/volume/scene.json').read_bytes()
assert sha(raw['scene.json'])==plan['ir_sha256']
control=json.loads(raw['data/volume-controls.json'])
assert control==test_file('volume-controls.json')
for stage_name in ['candidate',stage]:
    ir=w/'bin'/stage_name/'volume_ir'
    assert sha(ir.read_bytes())==json.loads((r/'builds'/(stage_name+'.json')).read_text())['sha256']['volume_ir']
    with tempfile.TemporaryDirectory(dir=w/'tmp') as folder:
        material=Path(folder)/'035.nb'
        material.write_bytes(raw['data/035.nb'])
        assert sp.check_output([ir,material])==raw['scene.json']
cap,options=vc.request(plan['width'],plan['height'],control['volume'])
assert cap==48 and float(options['NB_INSTANCED_NOISE'])==NOISE_TARGET==0.17 and options['NB_ADAPTIVE']==0
assert options['NB_SCENE_TRANSPORT']==flag(control['volume'])
assert options['NB_STILL_EXACT_GUIDES']==options['HB_STILL_EXACT_GUIDES']==0
assert options['NB_DEVICE']=='gpu' and options['NB_RENDER_CORE']==0 and options['DENOISE']==1
assert 'cap, opts = request(w, h, saved)' in raw['replay.py'].decode() and 'ms=draw(spp,seed)' in raw['cycles.py'].decode()
def cache():
    # Validate that existing addresses for all four modes survive. The fifth
    # mode owns a separate lazy bank, once per layout, not an extra high bit.
    host=render_file('metal_pt.rs').decode()
    msl=render_file('metal_pt.metal').decode()
    for needle in ['const RIG_FOG: u32 = 4;', 'let fog_mode = variant & 3;', 'if variant == RIG_FOG {',
                   'if variant > RIG_FOG','self.wf_rig[bank].get_or_init','wf_rig: [OnceLock<WfSlots>; 3]',
                   'const WF_GROUPS: usize = WF_BASE_GROUPS + 1 + MAX_RECT_ENTRIES as usize;',
                   'const WF_VARIANTS: usize = WF_GROUPS << 10;', '((shade.cache_group() << 2) | fog_mode as usize) << 2']:
        assert needle in host,needle
    assert 'FC_RIG_FOG = FC_FOG_VARIANT == 4u;' in msl
    assert 'FC_FOG_MODE = FC_RIG_FOG ? 1u : FC_FOG_VARIANT;' in msl
    assert host[host.index('slots[idx]',host.index('fn wf_spec(')):host.index('// Metal devices, queues')].count('variant,')==2
    rect,lights=[int(re.search('const '+s+r': \w+ = (\d+);',host)[1]) for s in ('MAX_RECT_ENTRIES','FIXED_LIGHTS')]
    groups=2*(1+2*rect+lights)+1+rect
    rows=[]
    for inline in (False,True):
        for bank,limit in enumerate([groups*(int(inline)+1)]*2+[3]):
            seen=set()
            for group in range(limit):
                for fog in range(5):
                    for flags in range(256):
                        slot=((group<<2 | (fog&3))<<8)|flags
                        key=(fog==4,bank,slot)
                        assert key not in seen and slot<limit*1024
                        if fog<4:assert slot==(group*4+fog)*256+flags
                        seen.add(key)
            assert len(seen)==limit*5*256
            rows.append(dict(inline=inline,bank=bank,addresses=len(seen)))
    return rows
data=dict(tree=tree['tree'],rendered=False,package=sha(pack.read_bytes()),files={k:sha(b) for k,b in raw.items()},
    same_ir=True,same_settings=True,plan=plan,command=['gpu_bench','still','035.nb',plan['width'],plan['height'],cap,2,'TEMP'],
    shared=options,seeds=plan['seeds'],cache_check=cache())
(r/'r4-preflight.json').write_text(json.dumps(data,indent=2)+'\n')
print(tree['tree'],data['command'],sum(row['addresses'] for row in data['cache_check']))

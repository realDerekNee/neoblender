"""Replay an existing f04 and a smooth TIR witness. Use separate, disjoint destinations."""
from pathlib import Path
import copy, json, os, subprocess as sp, sys, hashlib
from fixtures import plane, mat, block, quad, scene
from profiles import BASE
# Pin the two original contact profiles independently of future product defaults.
PROFILES=dict(physics=dict(sample_clamp_indirect=0,blur_glossy=0,glossy_bounces=12),
              product=dict(sample_clamp_indirect=10,blur_glossy=1,glossy_bounces=4))
FLAGS=dict(physics="PHYSICS_REFERENCE=1",product="LEGACY_TRANSPORT=1")
from holdout import ROOT, BLENDER, put

def shift(c, dz):
    c = copy.deepcopy(c)
    for v in c['objects']['o0002']['vertices']:
        v[2] += dz
    return c

def witness():
    # A ray entering the vertical face at about 18.4 degrees hits the bottom at
    # an angle above critical. Black floor, bright, finite rear screen.
    # Exclude any paths continuing downwards by limiting the screen height.
    return scene(dict(o0000=plane(0,mat(0)),
             o0001=quad([[-4,1.5,0],[4,1.5,0],[4,1.5,2],[-4,1.5,2]],
                        mat(0, emission=[1,1,1],emission_strength=1)),
             o0002=block(-1,-.5,0,1,.5,1,mat(1,ior=1.5,transmission=1,roughness=0))),
             eye=(0,-3,1),aim=(0,0,0),up=(0,0,1),lens=180,w=96,h=48,spp=256)

def make(source, mode):
    c=json.loads(Path(source).read_text())['frames']['f04']
    c.update(w=240,h=135,spp=512)
    pairs={'f04':c}
    if mode=='physics':pairs['witness']=witness()
    return {f'{n}_{variant}_{i}':dict(shift(o,d),seed=seed)
            for n,o in pairs.items()
            for variant,d in [('touch',0.),('air',.0002),('overlap',-.002)]
            for i,seed in enumerate((190063,712391))}

def run(folder, source, mode, binary, device='cpu'):
    jobs=make(source, mode)
    if device=='metal':assert int(Path(os.environ['NB_BENCH_LOCK']).read_text())==os.getppid()
    folder.mkdir(parents=True, exist_ok=False)
    if binary=='cycles':
        # Keep the common adapter byte-for-byte except for witness emission and expected black controls.
        script=(ROOT/'paired_cycles.py').read_text()
        mark="        if m['transmission']:"
        assert script.count(mark)==1
        sc=script.replace(mark,"""        if m.get('emission_strength'):
            shader=nodes.new('ShaderNodeEmission')
            shader.inputs['Color'].default_value=m['emission']+[1]
            shader.inputs['Strength'].default_value=m['emission_strength']
            mat.node_tree.links.new(shader.outputs[0],nodes.new('ShaderNodeOutputMaterial').inputs[0])
            mesh.materials.append(mat)
            continue
"""+mark)
        # With a black receiver that actually penetrates the prism there
        # need not be any path to the screen. Preserve nonfinite checks.
        sc=sc.replace('or a.mean()<=0:', 'or (a.mean()<=0 and not name.startswith("witness_")):')
        (folder/'adapter.py').write_text(sc)
        plan=folder/'plan.json'
        put(plan,dict(cases=jobs,cycles={**BASE,**PROFILES[mode]},metal=device=='metal',repeats=0))
        with (folder/'render.log').open('w')as f:
            sp.run([BLENDER,'--background','--factory-startup','--python-exit-code','2','--python',
                str(folder/'adapter.py'),'--',str(plan)]+(['--cycles-device','METAL'] if device=='metal' else []),
                check=True,stdout=f,stderr=sp.STDOUT)
    else:
        p=Path(binary)
        put(folder/'build.json',dict(revision=Path(str(p)+'.sha').read_text().strip(),
               sha256=hashlib.sha256(p.read_bytes()).hexdigest(),profile=mode,device=device))
        put(folder/'plan.json',dict(cases=jobs,reciprocity={}))
        env={k:v for k,v in os.environ.items() if not k.startswith(('NB_','HB_'))}
        env.update(RAYON_NUM_THREADS='3')
        for flag in FLAGS[mode].split():
            k,v=flag.split('=')
            env['NB_'+k]=v
        with (folder/'actual.jsonl').open('w')as f,(folder/'render.log').open('w')as err:
            sp.run([p,folder/'plan.json',folder,device],check=True,env=env,stdout=f,stderr=err)
    for name,o in jobs.items():
        assert (folder/(name+'.f32')).stat().st_size==o['w']*o['h']*12

if __name__=='__main__':
    run(Path(sys.argv[1]),*sys.argv[2:])

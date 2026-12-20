"""Generate the blind benchmark after code freeze. No renderer-specific parameters."""
import hashlib
import json
import math
import random
import secrets
import subprocess as sp
from pathlib import Path

from fixtures import mat, quad, plane, block, lamp, scene
from profiles import BASE, PROFILES

ROOT = Path(__file__).resolve().parent
# A bundle includes three related views. They always stay in order.
FAMILIES = ('indirect', 'slats', 'spectrum', 'brushed', 'prism', 'reflection',
            'district', 'motion-0', 'motion-1', 'motion-2')
BUDGETS = {
    'full': dict(w=640, h=360, spp=128, reference=1024, trials=3, repeats=3),
    'smoke': dict(w=96, h=54, spp=16, reference=128, trials=1, repeats=0),
}
# Fractions, linear RGB. Values relative to a noisy control also have absolute caps.
LIMITS = dict(energy=.02, channel=.03, tile=.06, dark=.06, nrmse=.10,
              reference_noise=.035, excess=.005, temporal=.12, clip_gap=.01,
              negatives=0, isolated=0)


def canonical(obj):
    return json.dumps(obj, ensure_ascii=True, sort_keys=True, separators=(',', ':'),
                      allow_nan=False).encode()


def digest(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def suite():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (ROOT/name for name in (
                'blind.py','blind_score.py','holdout.py','build.py','adapter.py','closure.rs',
                'fixtures.py','profiles.py','run.py','probe.rs','timing.rs','paired_cycles.py','lock.sh','gpu_fifo.py'))}


def put(path, data):
    # Never replace another draw or a previous score.
    with path.open('xb') as f:
        f.write(canonical(data) + b'\n')


def load(path):
    return json.loads(path.read_text())


def freeze(directory, refs, tier, profile):
    if not refs or 'cycles' in refs or len(set(refs)) != len(refs):
        raise ValueError('Need unique candidate names')
    commits = {r: sp.check_output(['git','rev-parse','--verify','--end-of-options',
                                    r+'^{commit}'], text=True).strip() for r in refs}
    if len(set(commits.values())) != len(commits):
        raise ValueError('Duplicate candidate')
    if profile not in ('physics','product'):
        raise ValueError(profile)
    protocol = dict(version=1, candidates=commits, tier=tier, budget=BUDGETS[tier],
                    limits=LIMITS, profile=profile, settings={**BASE, **PROFILES[profile]},
                    suite=suite(), families=list(FAMILIES))
    directory.mkdir(parents=True, exist_ok=False)
    put(directory/'freeze.json', protocol)
    return digest(protocol)


def rotated(obj, angle):
    x,y = [sum(v[j] for v in obj['vertices'])/len(obj['vertices']) for j in (0,1)]
    c,s = math.cos(angle), math.sin(angle)
    for v in obj['vertices']:
        a,b = v[0]-x, v[1]-y
        v[:2] = [x+a*c-b*s, y+a*s+b*c]
    return obj


def make_case(family, entropy, budget):
    moving = family.startswith('motion-')
    group = 'motion' if moving else family
    r = random.Random(digest([entropy,group]))
    u = r.uniform
    def tone(lo=.12,hi=.85):
        return mat([u(lo,hi) for _ in range(3)])
    def column(x,y,size,height,m):
        return rotated(block(x-size,y-size,0,x+size,y+size,height,m),u(-.55,.55))
    env = u(.012,.08)
    lights = [lamp(u(-1.2,1.2),u(-1.4,-.3),u(2.5,3.2),u(.45,1.2),u(15,38))]
    objects = [plane(0,mat(u(.25,.72)),-8,8,-8,8),
               quad([[-4,2,0],[4,2,0],[4,2,3.6],[-4,2,3.6]],tone())]
    eye = [u(-.85,.85),-5,u(1.3,2.0)]
    target = [0,0,.67]
    lens = u(39,47)
    if group == 'indirect':
        # Hidden side illumination behind a return wall.
        env = 0
        lights = [lamp(-1.55,.76,2.3,u(.28,.7),u(25,42))]
        objects += [block(-2.2,-1,0,-2.1,2,2.7,tone()),
                    block(-2.1,-.38,0,-.78,-.19,2.45,tone()),
                    block(-2.2,-1,2.6,2.2,2,2.7,mat(.76)),
                    column(.43,.34,.41,1.23,mat(.7))]
    elif group == 'slats':
        env = u(.0001,.0008)
        lights = [lamp(.6,1.15,2.9,u(.15,.38),u(.25,.6))]
        for j in range(15):
            x = (j-7)*.25
            objects.append(rotated(block(x,.0,0,x+.048,.21,u(.73,1.35),tone()),u(-.6,.6)))
        objects.append(column(-.34,-.77,.26,.44,mat(.16)))
    elif group == 'spectrum':
        lights = []
        for j in range(r.randint(23,49)):
            l = lamp(u(-2,2),u(-1.5,1.5),u(1.9,3.4),u(.09,.31),u(.25,1.2))
            l['color'] = [u(.08,1) for _ in range(3)]
            lights.append(l)
        objects += [column(x,.13,.29,u(.4,1.38),tone()) for x in (-1.2,-.4,.4,1.2)]
    elif group == 'brushed':
        for i in range(5):
            objects.append(column((i-2)*.71,u(-.35,.35),.226,u(.57,1.42),
                                  mat(u(.67,.94),metallic=1,roughness=u(.19,.82))))
    elif group == 'prism':
        objects += [column(-.44,-.35,.41,1.16,mat(.99,transmission=1,
                    roughness=u(.04,.22),ior=u(1.33,1.62)))]
        for j in range(11):
            x = (j-5)*.33
            objects.append(block(x,.71,0,x+.23,.83,u(.4,1.57),tone()))
    elif group == 'reflection':
        lights = [lamp(u(.17,.85),-.24,2.75,u(.12,.35),u(9,18))]
        objects += [rotated(quad([[-1.48,-1,0],[-1.48,1.95,0],[-1.48,1.95,1.64],
                                 [-1.48,-1,1.64]],mat(1,metallic=1,roughness=0)),u(-.18,.18)),
                    column(.77,.11,.26,.72,tone())]
    elif group == 'district':
        # Many distinct objects and silhouettes. No instancing or hair path is implied.
        eye = [1.8,-5.3,3.25]
        for i in range(33):
            for j in range(23):
                objects.append(column((i-16)*.135,(j-11)*.146,.043,u(.04,1.26),tone()))
    elif moving:
        for j in range(8):
            objects.append(column((j-3.5)*.41,.4,.131,u(.63,1.3),tone()))
        x = (int(family[-1])-1)*.46+u(-.2,.2)
        objects.append(column(x,-.62,.225,1.32,mat([.72,.21,.06])))
    else:
        raise KeyError(family)
    for j,l in enumerate(lights):
        l['id'] = f'l{j}'
    return scene({f'o{i:04d}':o for i,o in enumerate(objects)},lights,env,
                 budget['w'],budget['h'],budget['spp'],lens,eye,target,[0,0,1])


def generate(protocol, nonce):
    entropy = digest([protocol,nonce])
    b = protocol['budget']
    seeds = random.Random(entropy).sample(range(1,2**30), b['trials']+2)
    frames = {f'f{i:02d}':make_case(k,entropy,b) for i,k in enumerate(FAMILIES)}
    # Use the same decimal geometry on all platforms and for both engines.
    frames = json.loads(canonical(frames), parse_float=lambda x: round(float(x),8))
    return dict(frames=frames, seeds=seeds[:-2], reference_seeds=seeds[-2:])


def draw(directory, commitment):
    protocol = load(directory/'freeze.json')
    if digest(protocol) != commitment or protocol['suite'] != suite():
        raise ValueError('Frozen protocol or harness changed')
    # Write the first nonce immediately, before any pixels or cases are computed.
    nonce = secrets.token_hex(32)
    put(directory/'nonce.json',dict(freeze=commitment,nonce=nonce))
    pack = generate(protocol, nonce)
    put(directory/'scenes.json',pack)
    return digest(pack)


def verify(directory, commitment):
    p = load(directory/'freeze.json')
    n = load(directory/'nonce.json')
    pack = load(directory/'scenes.json')
    if (digest(p)!=n['freeze'] or p['suite']!=suite() or p['budget']!=BUDGETS[p['tier']]
            or p['limits']!=LIMITS or p['families']!=list(FAMILIES)
            or p['settings']!={**BASE, **PROFILES[p['profile']]}
            or digest(pack)!=commitment or digest(generate(p,n['nonce']))!=commitment):
        raise ValueError('Invalid draw, budget, code or input digest')
    return p,pack

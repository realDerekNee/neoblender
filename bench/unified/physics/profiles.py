"""One source of settings for both renderers. All comparisons use scene-linear RGB."""
import math
from .fixtures import build, lamp

SEEDS = (233, 9941)
PAIRS = ('cornell', 'area', 'clamp1', 'clamp100', 'roughglass', 'direct', 'bounce', 'port2', 'port60')
PROFILES = {
    'physics': dict(sample_clamp_indirect=0, blur_glossy=0, glossy_bounces=12),
    # Independent unclamped control retains the same depth and BSDF as product.
    'product': dict(sample_clamp_indirect=0, blur_glossy=0, glossy_bounces=8),
    'control': dict(sample_clamp_indirect=0, blur_glossy=0, glossy_bounces=8),
    'clamped': dict(sample_clamp_indirect=10, blur_glossy=0, glossy_bounces=8),
    'legacy': dict(sample_clamp_indirect=10, blur_glossy=1, glossy_bounces=4),
    'legacy-control': dict(sample_clamp_indirect=0, blur_glossy=1, glossy_bounces=4),
}
BASE = dict(max_bounces=12, diffuse_bounces=4, transmission_bounces=12,
            transparent_max_bounces=8, volume_bounces=0, sample_clamp_direct=0,
            pixel_filter_type='BLACKMAN_HARRIS', filter_width=1.5, use_denoising=False,
            use_adaptive_sampling=False, caustics_reflective=True, caustics_refractive=True)
FLAGS = dict(physics='PHYSICS_REFERENCE=1', product='', control='PHYSICS_UNCLAMPED=1',
             clamped='CLAMP_INDIRECT=1', legacy='LEGACY_TRANSPORT=1')
FLAGS['legacy-control'] = 'LEGACY_TRANSPORT=1 PHYSICS_UNCLAMPED=1'


def validate_transport(adapter, profiles):
    if 'product' in profiles and adapter not in ('native-r6','native-r7'):
        raise ValueError('Product requires the native R6 or R7 mapping. Replay frozen R5 draws at 6a955c5.')


# Frozen R1 sharp+delta port60 average at 2d02f92 (512 spp x three).
# Empirical cross-check, independent of the version being judged.
PORT60 = 0.10048889895280202

def dark_cases():
    out = {}
    for rho in (.69, .71):
        c = build()['cases']['di32']
        c['objects']['p']['material']['base_color'] = [rho]*3
        for light in c['lights']:
            light['energy'] *= .025*.8/rho
        for seed in (17431,69061,91387):
            out[f'di32_w192a{round(100*rho)}_{seed}'] = dict(c,w=192,h=192,seed=seed,spp=160)
    return out

PILOT = ('ADAPTIVE=0.01 DENOISER=quality CORE_LOBES=1 CORE_FOCUS=12 CORE_REFINE=80 '
         'CORE_SURROUND=8 CORE_EARLY_SPAN=1 CORE_DIFFUSE=0 CORE_AUX=selective CORE_ROI=16 '
         'CORE_GLASS_AUX=albedo CORE_DIM=4 CORE_RECT=2 CORE_STABLE=3 CORE_DARK=1 CORE_OPAQUE_REFINE=48')

def authored(cases):
    # Freeze the original sharp 8-glossy comparison as authored Cycles
    # settings. The HDR slab explicitly asks for a 100-unit indirect clamp.
    return {k:dict(v,cycles=dict(PROFILES['product'],
                   sample_clamp_indirect=100 if k.partition('_')[0]=='clamp100' else 0))
            for k,v in cases.items()}

def settings(job,case):
    c = dict(job['cycles'],samples=case['spp'],seed=case['seed'])
    if job['profile']=='product':
        c.update(case.get('cycles',{}))
    return c

def paired_cases():
    cases = build()['cases']
    return authored({f'{k}_{seed}':dict(cases[k], seed=seed, spp=2048 if k=='cornell' else 512)
            for k in PAIRS for seed in SEEDS})

def needle_cases():
    cases = build()['cases']
    return {'tiny'+k+'_'+str(seed):dict(cases[k], lights=[lamp(1,0,2,.04,math.pi*.64)], seed=seed, spp=128)
            for k in ('direct','bounce') for seed in (17431,69061,91387)}

def plan(profile):
    return dict(profile=profile, cycles={**BASE, **PROFILES[profile]}, cases=paired_cases())


def cases():
    common = build()['cases']
    del common['cornell']  # scored from two same-seed, same-spp paired images
    return authored({**common, **paired_cases(), **needle_cases()})

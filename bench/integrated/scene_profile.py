"""Fail closed on missing or overridden Cycles settings in any measurement or reference."""
import json
import math
from pathlib import Path

CONTROLS = ('sample_clamp_direct', 'sample_clamp_indirect', 'blur_glossy')
LIMITS = ('max_bounces', 'glossy_bounces', 'diffuse_bounces', 'transmission_bounces',
          'volume_bounces', 'transparent_max_bounces')


def settings(saved):
    controls = [saved.get(k) for k in CONTROLS]
    limits = [saved.get(k) for k in LIMITS]
    if not all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in controls):
        raise ValueError("missing or invalid saved clamp/filter")
    if not all(type(v) is int and v >= 0 for v in limits):
        raise ValueError("missing or invalid saved depth")
    return controls, limits


def require_saved(saved, *records):
    controls, limits = settings(saved)
    if not records:
        raise ValueError("missing measured profile")
    for r in records:
        for key, expected in (('profile', 'scene'), ('applied_profile', 'scene'), ('source_controls', controls),
                              ('controls', controls), ('transport_depth', limits[:2]), ('path_limits', limits)):
            if r.get(key) != expected or r.get('region'):
                raise ValueError(f"saved profile mismatch: {key} expected {expected}, got {r.get(key)}")
        if not all(type(v) is int for v in r['path_limits'] + r['transport_depth']):
            raise ValueError("invalid measured depth")
        if not all(type(v) in (int, float) for v in r['controls'] + r['source_controls']):
            raise ValueError("invalid measured controls")


def require_parts(saved, directory, record):
    require_saved(saved, record)
    if record["parts"] < 1:
        raise ValueError("empty reference")
    if record["parts"] == 1:
        return
    seeds = []
    for i in range(record["parts"]):
        path = Path(directory) / f'{record["tag"]}.p{i}.json'
        part = json.loads(path.read_text())
        require_saved(saved, part)
        if part["part"] != i or any(part[k] != record[k] for k in ("name", "tag", "parts", "spp", "height", "width")):
            raise ValueError("mixed scene reference parts")
        seeds.extend(part['seeds'])
    if seeds != record['seeds'] or len(set(seeds)) != len(seeds):
        raise ValueError("mixed seed sequence in saved reference")


def from_file(base, name):
    path = 'volume-controls.json' if name == 'volume' else 'saved-controls.json'
    return json.loads((Path(base) / path).read_text())[name]


def flag(saved):
    controls, limits = settings(saved)
    if (controls[0] or not all(saved.get(k) is True for k in ('caustics_reflective', 'caustics_refractive'))
            or any(saved.get(k) != 0 for k in ('min_light_bounces', 'min_transparent_bounces'))):
        raise ValueError('unsupported product transport, use the prepared importer')
    return ','.join(map(str, controls + limits))


def require_effective(text, saved):
    values = [line.split('NB_SCENE_EFFECTIVE ', 1)[1].strip()
              for line in text.splitlines() if 'NB_SCENE_EFFECTIVE ' in line]
    if not values or any(s != flag(saved) for s in values):
        raise ValueError(f'missing or overridden Metal scene settings {values}')

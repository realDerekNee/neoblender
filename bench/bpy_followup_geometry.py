#!/usr/bin/env python3
"""Compare newly supported native bpy patterns with a single resident Blender.

Accepts before/after inventory files. Runs only newly kernel-accepted scripts;
uses a temporary CWD per backend. Restrict the fixture set to local, scene-only
corpus responses (no LLM or network use). Geometry timing isn't a speed metric.
"""
import argparse
import ast
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np

from bpy_compat_bench import ROOT, mesh_metrics, source


def eligible(text):
    # No scripts from outside the locally generated scene corpus. Don't execute
    # anything with external file I/O, render, save, or an unexpected output.
    tree = ast.parse(text)
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            modules = [x.name for x in n.names] if isinstance(n, ast.Import) else [n.module]
            if any(m not in ('bpy', 'bmesh', 'math', 'mathutils', 'bpy_extras',
                             'bpy_extras.anim_utils', 'os', 'os.path') for m in modules):
                return False
        if isinstance(n, ast.Call):
            call = ast.unparse(n.func)
            if call.startswith(('bpy.ops.render', 'bpy.ops.wm.save_', 'os.')) and call not in ('os.path.join', 'os.getcwd'):
                return False
            if call in ('open', 'eval', 'exec', '__import__', 'input'):
                return False
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            if n.value.startswith(('/', '~', '../')) or ('glb' in n.value.lower() and n.value.lower().endswith('.glb') and n.value != 'output.glb'):
                return False
    return True


def main(a):
    before = json.loads(a.before.read_text())
    after = json.loads(a.after.read_text())
    previous = {path: (ok, why) for path, ok, why in before['kernel_results']}
    groups = defaultdict(list)
    for path, ok, why in after['kernel_results']:
        if ok and not previous[path][0]:
            groups[previous[path][1]].append(path)
    a.out.mkdir(parents=True, exist_ok=True)
    cases = []
    for blocker, paths in sorted(groups.items(), key=lambda p: (-len(p[1]), p[0])):
        # Seed at least one fixture from every newly unlocked blocker. Optional
        # second reps and --all verify even more variants.
        paths = sorted(paths, key=lambda p: ('replay_broken' in p, '.repair.' not in p, p))
        eligible_paths = [p for p in paths if eligible(source(ROOT/p))]
        cases.extend((blocker, path) for path in (eligible_paths if a.all else eligible_paths[:a.per_pattern]))
    binary = ROOT/'target/release/neoblender'
    records = []
    # TemporaryDirectory creates a short unique socket path under /tmp.
    with tempfile.TemporaryDirectory(prefix='nb-bpy-geo-', dir='/tmp') as server:
        env = dict(os.environ, NEOBLENDER_BLENDER_SOCKET=f'{server}/blender.sock')
        warm = Path(server)/'warm.py'
        warm.write_text('import bpy\nbpy.ops.wm.read_factory_settings(use_empty=True)\nbpy.ops.mesh.primitive_cube_add()\n')
        try:
            subprocess.run([str(binary), 'bpy', str(warm), '--blender-only', '--out', f'{server}/warm.glb'],
                           env=env, cwd=server, check=True, capture_output=True, timeout=120)
            for i, (blocker, path) in enumerate(cases):
                rec = dict(id=i, path=path, first_blocker=blocker, backends={})
                case = a.out/f'{i:03d}'
                case.mkdir(exist_ok=True)
                text = source(ROOT/path)
                script = case/'input.py'
                script.write_text(text)
                explicit_out = [] if 'export_scene.gltf' in text else ['--out', 'output.glb']
                for label, opt in [('native', '--native-only'), ('blender', '--blender-only')]:
                    wd = case/label
                    wd.mkdir(exist_ok=True)
                    out = wd/'output.glb'
                    if out.exists():
                        out.unlink()
                    try:
                        cp = subprocess.run([str(binary), 'bpy', str(script), opt, *explicit_out],
                                            env=env, cwd=wd, capture_output=True, text=True, timeout=120)
                        geo = mesh_metrics(out) if cp.returncode == 0 and out.is_file() else None
                        rec['backends'][label] = dict(ok=geo is not None, geometry=geo, stdout=cp.stdout, stderr=cp.stderr)
                    except Exception as exc:
                        rec['backends'][label] = dict(ok=False, error=str(exc))
                n, b = (rec['backends'][x] for x in ('native', 'blender'))
                if n['ok'] and b['ok']:
                    ng, bg = n['geometry'], b['geometry']
                    rec['aabb_max_error_m'] = float(np.max(np.abs(np.asarray(ng['aabb_min']+ng['aabb_max'])-np.asarray(bg['aabb_min']+bg['aabb_max']))))
                    rec['volume_relative_error'] = abs(ng['volume_m3']-bg['volume_m3'])/max(1e-9, bg['volume_m3'])
                    rec['mesh_count_matches'] = ng['mesh_count'] == bg['mesh_count']
                print(i, path.split('/responses/')[-1], n['ok'], b['ok'],
                      rec.get('aabb_max_error_m'), rec.get('volume_relative_error'), flush=True)
                records.append(rec)
                (a.out/'geometry.json').write_text(json.dumps(records, indent=2))
        finally:
            subprocess.run([str(binary), 'blender', 'shutdown'], env=env, cwd=server, capture_output=True, timeout=30)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--before', type=Path, required=True)
    p.add_argument('--after', type=Path, required=True)
    p.add_argument('--out', type=lambda s: Path(s).resolve(), required=True)
    p.add_argument('--per-pattern', type=int, default=1)
    p.add_argument('--all', action='store_true')
    main(p.parse_args())

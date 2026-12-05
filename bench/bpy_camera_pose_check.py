#!/usr/bin/env python3
"""Compare newly accepted bpy camera/Track To poses against actual Blender.

Uses only the tracked, scene-building corpus covered by bpy_followup_geometry's
eligibility check; each script runs in its own output directory and the same
resident Blender process. Checks integer-frame poses, mesh export bounds and
GLB perspective metadata, not arbitrary subframe or shader fidelity.
"""
import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np

from bpy_compat_bench import ROOT, mesh_metrics, source
from bpy_followup_geometry import eligible

POSE_WRAPPER = '''
import bpy, json
from mathutils import Vector
_nb_scene = bpy.context.scene
_nb_ref = []
for _nb_f in range(_nb_scene.frame_start, _nb_scene.frame_end + 1):
    _nb_scene.frame_set(_nb_f)
    bpy.context.view_layer.update()
    _nb_c = _nb_scene.camera
    _nb_m = _nb_c.matrix_world
    _nb_r = _nb_m.to_quaternion()
    _nb_ref.append(dict(frame=_nb_f, position=list(_nb_m.translation),
        forward=list(_nb_r @ Vector((0,0,-1))), up=list(_nb_r @ Vector((0,1,0)))))
with open('camera_poses.json', 'w') as _nb_out:
    json.dump(_nb_ref, _nb_out)
'''


def glb_json(path):
    data = path.read_bytes()
    n, kind = struct.unpack_from('<II', data, 12)
    if kind != 0x4E4F534A:
        raise ValueError('not a glTF JSON chunk')
    return json.loads(data[20:20+n])


def normalized(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def native_pose(scene, frame):
    cam = scene['cameras'][0]
    pos, target = np.array(cam['position']), np.array(cam['target'])
    for track in scene['animations']:
        if track['target_id'] != cam['id']:
            continue
        kind = track['channel']['kind']
        if kind not in ('camera_pos', 'camera_target'):
            continue
        key = next(k for k in track['keyframes'] if k['frame'] == frame)
        if kind == 'camera_pos': pos = np.array(key['value'])
        else: target = np.array(key['value'])
    forward = normalized(target-pos)
    up = np.cross(normalized(np.cross(forward, cam['up'])), forward)
    return pos, forward, up


def main(a):
    old = {p: ok for p, ok, _ in json.loads(a.before.read_text())['kernel_results']}
    new = [(p, reason) for p, ok, reason in json.loads(a.after.read_text())['kernel_results'] if ok and not old[p]]
    a.out.mkdir(parents=True, exist_ok=True)
    binary = ROOT/'target/release/neoblender'
    records = []
    with tempfile.TemporaryDirectory(prefix='nb-camera-pose-', dir='/tmp') as sock:
        env = dict(os.environ, NEOBLENDER_BLENDER_SOCKET=f'{sock}/blender.sock')
        try:
            for i, (p, _) in enumerate(new):
                text = source(ROOT/p)
                rec = {'path': p}
                if not eligible(text):
                    records.append(dict(rec, skipped='outside trusted local scene fixture subset'))
                    continue
                case = a.out/f'{i:03d}'
                native, actual = case/'native', case/'blender'
                native.mkdir(parents=True, exist_ok=True); actual.mkdir(parents=True, exist_ok=True)
                src = case/'input.py'; src.write_text(text)
                wrapper = case/'reference.py'; wrapper.write_text(text+'\n'+POSE_WRAPPER)
                extra = [] if 'export_scene.gltf' in text else ['--out', 'output.glb']
                try:
                    cp = subprocess.run([str(binary), 'bpy', str(src), '--native-only', '--ir', 'native.json', *extra], cwd=native, env=env, capture_output=True, text=True, timeout=120)
                    (native/'log.txt').write_text(cp.stdout+cp.stderr)
                    cp.check_returncode()
                    scene = json.loads((native/'native.json').read_text())
                    if not scene['cameras']:
                        records.append(dict(rec, skipped='no camera')); continue
                    cp = subprocess.run([str(binary), 'bpy', str(wrapper), '--blender-only', *extra], cwd=actual, env=env, capture_output=True, text=True, timeout=120)
                    (actual/'log.txt').write_text(cp.stdout+cp.stderr)
                    cp.check_returncode()
                    ref = json.loads((actual/'camera_poses.json').read_text())
                    errors = [np.abs(np.array(native_pose(scene, x['frame']))-np.array([x['position'],x['forward'],x['up']])) for x in ref]
                    max_err = np.max(errors, axis=(0,2))
                    rec.update(ok=True, frames=len(ref), pos_max_error_m=float(max_err[0]), forward_max_component_error=float(max_err[1]), up_max_component_error=float(max_err[2]))
                    if (native/'output.glb').exists() and (actual/'output.glb').exists():
                        ng,bg = mesh_metrics(native/'output.glb'),mesh_metrics(actual/'output.glb')
                        rec.update(mesh_count_matches=ng['mesh_count']==bg['mesh_count'], aabb_max_error_m=float(np.max(np.abs(np.array(ng['aabb_min']+ng['aabb_max'])-np.array(bg['aabb_min']+bg['aabb_max'])))))
                        nj,bj=glb_json(native/'output.glb'),glb_json(actual/'output.glb')
                        rec['glb_camera_count_matches']=len(nj.get('cameras',[]))==len(bj.get('cameras',[]))
                        if nj.get('cameras') and bj.get('cameras'):
                            n,b=nj['cameras'][0]['perspective'],bj['cameras'][0]['perspective']
                            rec['glb_perspective_max_error']=max(abs(n[k]-b[k]) for k in ('aspectRatio','yfov','znear','zfar'))
                            rec['glb_camera_channels']=[c['target']['path'] for anim in nj.get('animations',[]) for c in anim['channels'] if 'camera' in nj['nodes'][c['target']['node']]]
                except Exception as e:
                    rec.update(ok=False,error=str(e))
                print(i,p.split('/responses/')[-1],rec.get('ok'),rec.get('pos_max_error_m'),rec.get('forward_max_component_error'),rec.get('up_max_component_error'),flush=True)
                records.append(rec)
                (a.out/'camera_validation.json').write_text(json.dumps(records,indent=2))
        finally:
            subprocess.run([str(binary),'blender','shutdown'],cwd=sock,env=env,capture_output=True,timeout=30)
    (a.out/'camera_validation.json').write_text(json.dumps(records,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--before',type=Path,required=True)
    p.add_argument('--after',type=Path,required=True)
    p.add_argument('--out',type=lambda s:Path(s).resolve(),required=True)
    main(p.parse_args())

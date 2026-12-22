"""R27b diagnostic only. A single registered FIFO lease, one frame with each filter."""
import argparse
import json
from pathlib import Path
import subprocess
import sysconfig
import tempfile

import numpy as np
from PIL import Image

import run
from leases import Queue
from plan import ROOT, INTEGRATED, HUGE, HERE, check, clean_env, data, digest, write


def export(exe, work, out):
    scene = work/"fixture"
    model = work/"model"
    scene.mkdir()
    model.mkdir()
    env = dict(clean_env(), NB_MATERIAL_NODES="1", NB_PACK_IMAGES="1", NB_LARGE_ATLAS="1",
               NB_DEVICE="cpu", TMPDIR=str(work))
    cfg = dict(out=str(scene), blend=str(model/"texture.blend"), height=384, view_layer="ViewLayer",
               bulk_mesh=True, edits=None, seal=False, base=None, incremental=False, reuse_from=None,
               pillow=sysconfig.get_paths()["purelib"])
    for name, args in [("chart", ["-P", HERE/"smoke_fixture.py", "--", model]),
                       ("export", ["-P", INTEGRATED/"compat/instance_entry.py", "-P",
                                   HUGE/"instanced.py", "--", json.dumps(cfg)])]:
        with (out/(name+".log")).open("xb") as log:
            subprocess.run([exe, "-b", "--factory-startup", "-Y", "--offline-mode", "-t", "2",
                            "--python-exit-code", "1", *args], cwd=ROOT, env=env, check=True,
                           timeout=120, stdout=log, stderr=subprocess.STDOUT)
    write(out/"inputs.json", check_fixture(work))
    return scene


def check_fixture(root):
    # Inspect the actual exported bytes and shader graph, not the input names.
    folder=root/'fixture'

    n=json.loads((folder/'native.json').read_text())
    bindings=json.loads((folder/'controls.json').read_text())['images']
    assert n['width']==640 and n['height']==384 and len(n['materials'])==2 and not n['notes']
    assert bindings=={'chart.png':[0,65536,True],'tilt.png':[1,65536,True]}
    evidence=dict(bindings=bindings, materials=[], packed_inputs=[], geometry=n['stats'])
    for k,mat in enumerate(n['materials']):
        graph=mat['node_graph']
        norm=graph['leaves'][0][2][2]
        ref=graph['bump_reference']
        assert norm!=ref and graph['ops'][norm][:2]==['normal',0] and graph['ops'][ref][0]=='bump'
        assert graph['ops'][graph['ops'][norm][2][0]][:2]==['image8',1]
        assert not graph['limits'] and 'MikkTSpace' in graph['needs']
        assert mat['node_instance'][10][3]==1 and mat['node_attr']==k
        modes={op[3][0][0]:op[1] for op in graph['ops'] if op[0]=='image8'}
        assert modes=={0:65,1:1}
        v=np.fromfile(folder/f'attr{k}.rgba',dtype='<f4').reshape(-1,4)
        assert np.isfinite(v).all() and np.allclose(np.linalg.norm(v[:,:3],axis=1),1.,atol=1e-5)
        signs=np.unique(v[:,3]).tolist()
        if k==0:assert np.allclose(v,[1,0,0,1])
        else:assert signs==[-1,1]
        evidence['materials'].append(dict(name=mat['name'], modes=modes, normal=norm, bump=ref, tangents=len(v), signs=signs))
    for k,name in enumerate(['chart','tilt']):
        png=root/'model'/(name+'.png')
        image=np.array(Image.open(png))
        packed=folder/f'node{k}.rgba'
        raw=np.fromfile(packed,dtype='u1').reshape(512,512,4)
        assert np.array_equal(image,raw[::-1,:,:3]) and np.all(raw[:,:,3]==255)
        green=np.unique(raw[:,:,1]).tolist()
        if k==1:
            assert green==[63,128,192] and raw[50,60,1]==192 and raw[50,425,1]==63
        evidence['packed_inputs'].append(dict(name=png.name, png=digest(png),packed=digest(packed),
                                              byte_equal_after_row_order=True,green=green))
    assert sum(m['tangents'] for m in evidence['materials'])==n['stats']['corners']
    return evidence


def capture(ticket, scene, exe):
    inputs = {f:digest(f) for f in scene.iterdir() if f.is_file()}
    check(inputs and not list(scene.glob("*.film")), "expected a fresh snapshot")
    rows = {}
    for mode in ("on", "off"):
        env = dict(clean_env(), NB_MATERIAL_NODES="1", NB_PACK_IMAGES="1", NB_LARGE_ATLAS="1",
                   NB_INSTANCED_DETAIL="0", NB_CLAMP_INDIRECT="1", NB_PHYSICS_REFERENCE="0",
                   TMPDIR=str(scene.parent))
        if mode == "off":
            env["NB_INSTANCED_TEXTURES"] = "0"
        text = ticket.call(mode, [exe, scene, "8", "607", "1", mode], env)
        row, = [json.loads(x[7:]) for x in text.splitlines() if x.startswith("RESULT ")]
        write(ticket.path/(mode+".json"), row)
        commands = row["metal_commands"]
        check(commands["valid"] and commands["count"] > 0 and 0 < commands["max_ms"] < 100,
              mode+" invalid Metal command or >=100 ms")
        check(row["device"].startswith("Apple ") and row["metal_rt"], "expected Apple Metal")
        check((row["width"], row["height"], row["spp"], row["seed"], len(row["ms"])) ==
              (640, 384, 8, 607, 1), "wrong camera or frame count")
        check(row["node_textures"] == (2 if mode == "on" else 0), mode+" wrong texture path")
        check(all(digest(p)==sha for p,sha in inputs.items()), "input changed")
        rows[mode] = dict(commands=commands, textures=row["node_textures"],
                          film=digest(scene/(mode+"-0.film")))
    return rows


def pixels(path):
    raw = np.fromfile(path, dtype="<f4").reshape(384, 640, -1, 4)
    check(raw.shape[2] in (3, 4) and np.isfinite(raw).all(), "invalid camera planes")
    # Instanced film rows already match the diagnostic image orientation.
    linear = raw[:, :, 0, :3] / 8
    x = np.clip(linear, 0, 1)
    rgb = np.where(x <= 0.0031308, 12.92*x, 1.055*x**(1/2.4)-0.055)
    return np.rint(rgb*255).astype(np.uint8)


def compare(images, out):
    a, b = images["on"], images["off"]
    check(a.shape == b.shape == (384, 640, 3), "wrong frame size")
    proof = {}
    for label, left in [("plane", 24), ("sphere", 334)]:
        regions = [im[52:332,left:left+280] for im in (a, b)]
        diff = np.abs(regions[0].astype(np.int16) - regions[1])
        file = out/(label+"-100.png")
        Image.fromarray(np.concatenate(regions, axis=1)).save(file)
        proof[label] = dict(crop=[left,52,280,280], left="on", right="off", sha256=digest(file),
                            mean=float(diff.mean()), p99=float(np.percentile(diff,99)), peak=int(diff.max()))
    levels = {key:[float(im[260:314,x:x+90].mean()) for x in (45,185)] for key,im in images.items()}
    write(out/"crops.json", dict(regions=proof, green_192_63=levels))
    for label, (plus, minus) in levels.items():
        check(plus > minus > 0, label+" inverted or missing green response")
    for region in (slice(24,304), slice(334,614)):
        left, right = [im[52:332,region].astype(float).ravel() for im in (a,b)]
        check(min(left.std(),right.std()) > 0,
              "texture smoke discrepancy, inspect the native-size crops")
    return proof


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--freeze", required=True)
    parser.add_argument("--blender", type=Path, default=run.EXE)
    opt = parser.parse_args()
    check(__debug__, "run without -O")
    check(run.source_tree()==opt.freeze, "wrong frozen sources")
    bins = run.build_info()
    opt.blender = opt.blender.resolve()
    host = run.machine_info(opt.blender)
    reg = run.host_checks.require(run.REGISTRATION,opt.freeze,host,opt.blender,"timing")
    out = opt.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    queue = Queue(out, minimum=10*run.GIB, registration=reg)
    queue.check_space()
    with tempfile.TemporaryDirectory(dir=out) as scratch:
        scene = export(opt.blender, Path(scratch), out)
        with queue.take("texture-smoke") as ticket:
            rows = capture(ticket, scene, ROOT/"target/release/examples/instanced")
        check(data(ticket.path/"lease.json")["valid"], "invalid lease")
        images = {k:pixels(scene/(k+"-0.film")) for k in rows}
        for key, image in images.items():
            Image.fromarray(image).save(out/(key+".png"))
        proof = compare(images, out)
    write(out/"smoke.json", dict(revision=opt.freeze, renderer=bins["examples/instanced"],
                                 host=host, rows=rows, crops=proof, scored=False))
    report = ["# R27b 硬件纹理冒烟", "", run.host_checks.heading(host), "", opt.freeze, "",
              "原像素裁片左侧开，右侧关。平面下方灰带左亮右暗，球面检查接缝、切线和纹理。",
              "每条路径各一帧，固定 8 样本和种子 607。仅作诊断，未参与计分。", ""]
    for name in ("on", "off"):
        report.append(f"* {name} 最长 Metal 命令 {rows[name]['commands']['max_ms']:.4f} ms")
    for name in ("plane", "sphere"):
        report.extend(["", f"![{name}]({name}-100.png)"])
    (out/"SMOKE.md").write_text("\n".join(report)+"\n")
    print(out/"SMOKE.md")


if __name__ == "__main__":
    main()

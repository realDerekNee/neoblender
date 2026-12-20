"""Render the original scene with its area and environment assigned to Cycles light groups."""
from pathlib import Path
import sys
import os
import json
import hashlib
import subprocess as sp
import tempfile
import numpy as np


def blender(folder):
    import bpy
    task=json.loads((folder/"task.json").read_text())
    sys.path.insert(0,task["scripts"])
    from reference import setup
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene=bpy.context.scene
    scene.render.engine="CYCLES"
    scene.cycles.device="CPU"
    scene.render.threads_mode,scene.render.threads="FIXED",5
    scene.render.resolution_percentage=100
    scene.render.use_border=scene.render.use_compositing=scene.render.use_sequencer=False
    im=scene.render.image_settings
    if hasattr(im,"media_type"): im.media_type="MULTI_LAYER_IMAGE"
    im.file_format,im.color_depth="OPEN_EXR_MULTILAYER","32"
    im.exr_codec="NONE"
    layer=scene.view_layers[0]
    for name in ("Lamp","World"): layer.lightgroups.add(name=name)
    for mode in ("diffuse","glossy","transmission"):
        for kind in ("direct","indirect","color"):
            setattr(layer,"use_pass_"+mode+"_"+kind,True)
    layer.use_pass_emit=layer.use_pass_environment=True
    layer.update_render_passes()
    meta={}
    for role in ("product","control"):
        job=json.loads((folder/role/"plan.json").read_text())
        first=next(iter(job["cases"].values()))
        if role=="product":
            setup(scene,first)
            scene.world.lightgroup="World"
            ls=[obj for obj in scene.objects if obj.type=="LIGHT"]
            assert len(ls)==1 and ls[0].data.type=="AREA"
            ls[0].lightgroup="Lamp"
        for name,v in job["cases"].items():
            assert v["frame_id"]==first["frame_id"]
            assert v["w"]==v["h"]==16
            settings=dict(job["cycles"],samples=v["spp"],seed=v["seed"])
            for k,value in settings.items(): setattr(scene.cycles,k,value)
            assert scene.cycles.device=="CPU" and scene.cycles.use_light_tree
            assert all(getattr(scene.cycles,k)==value for k,value in settings.items())
            scene.render.resolution_x,scene.render.resolution_y=16,16
            scene.render.filepath=str(folder/role/(name+".exr"))
            if bpy.ops.render.render(write_still=True,layer=layer.name)!={"FINISHED"}: raise RuntimeError(name)
            meta[role+"/"+name]=settings
    (folder/"actual.json").write_text(json.dumps(dict(version=bpy.app.version_string,device=scene.cycles.device,
           tree=scene.cycles.use_light_tree,groups=[g.name for g in layer.lightgroups],settings=meta)))


def run():
    from drive import Run, STAGE, sha, lease, dump
    from tree_probe import REPORT, REV
    from compare import index, js, save
    lease()
    v=Run(REV)
    from recheck import SEEDS, paired, runner
    paired.SEEDS=SEEDS
    recipes={"r3921":dict(runner.draw()["r3921"],spp=1024)}
    reader=STAGE/"read_groups"
    assert reader.is_file()
    prior=index(REPORT.parents[2]/"r10/measurements/r3921-tree-seeds.csv",("use_light_tree","engine","seed"))
    chunks={}
    with tempfile.TemporaryDirectory(dir=STAGE) as td:
        folder=Path(td)
        for role in ("product","control"):
            job=paired.prepare(folder/role,recipes,profile=role)
            assert len(job["cases"])==len(SEEDS)
        dump(folder/"task.json",dict(scripts=str(runner.FUZZ)))
        env={k:v for k,v in os.environ.items() if not k.startswith(("NB_","HB_"))}
        process=sp.run(["nice","-n","13",paired.BLENDER,"-b","--factory-startup","-Y","--python-exit-code","2",
                        "-P",str(Path(__file__).resolve()),"--",folder],capture_output=True,text=True,env=env)
        if process.returncode: raise RuntimeError((process.stdout+process.stderr)[-1150:])
        meta=js(folder/"actual.json")
        paths=sorted(folder.glob("*/*.exr"))
        assert len(paths)==len(meta["settings"])==2*len(SEEDS)
        details=sp.run([reader,*paths],capture_output=True,text=True)
        print(details.stdout,details.stderr,flush=True)
        details.check_returncode()
        print("layers",[p.name.split(".exr.")[1] for p in paths[0].parent.glob(paths[0].name+".*.f32")],flush=True)
        passes=[p.name.split(".exr.")[1][:-4] for p in paths[0].parent.glob(paths[0].name+".*.f32")]
        for role in ("product","control"):
            for layer in ("Combined","Combined_Lamp","Combined_World"):
                matches=[n for n in passes if n.replace(" ","_")==layer]
                if not matches: raise RuntimeError((meta["groups"],passes))
                raw,=matches
                chunks[role,layer]=np.stack([np.fromfile(folder/role/(f"r3921_0_{seed}.exr.{raw}.f32"),"<f4")
                                                 .reshape(16,16,3).astype(float) for seed in SEEDS])
    sums=[]
    for role in ("product","control"):
        z=chunks[role,"Combined"]-chunks[role,"Combined_Lamp"]-chunks[role,"Combined_World"]
        sums.append(float(abs(z).max()))
    x,y=chunks["product","Combined"],chunks["control","Combined"]
    assert np.isfinite(x+y).all()
    def loss(layer,i):
        return 100*(chunks["control",layer][i]-chunks["product",layer][i]).mean()/y[i].mean()
    rows=[]
    for i,seed in enumerate(SEEDS):
        digest=hashlib.sha256(x[i].tobytes()+y[i].tobytes()).hexdigest()
        old=prior["True","cycles",str(seed)]
        rows.append(dict(seed=seed,same_RGB=digest==old["digest"],digest=digest,
                         delta_product=x[i].mean()-float(old["mean"]),delta_control=y[i].mean()-float(old["control"]),
                         total_pp=loss("Combined",i),lamp_pp=loss("Combined_Lamp",i),world_pp=loss("Combined_World",i)))
    report=dict(version=meta["version"],device=meta["device"],groups=meta["groups"],tree=meta["tree"],
        reference_py=sha(runner.FUZZ/"reference.py"),reader=sha(reader),settings_count=len(meta["settings"]),
        seeds=len(SEEDS),same_seeds=sum(r["same_RGB"] for r in rows),max_residual_RGB=sums,
        total_pp=loss("Combined",slice(None)),lamp_pp=loss("Combined_Lamp",slice(None)),
        world_pp=loss("Combined_World",slice(None)))
    print(report,flush=True)
    assert max(sums)<.0001 and report["same_seeds"]==len(SEEDS)
    assert all(abs(r[q])<1.e-6 for q in ("delta_product","delta_control") for r in rows)
    save(REPORT/"cycles-groups.csv",rows)
    dump(REPORT/"cycles-groups.json",report)
    lease()


if __name__=="__main__":
    if not __debug__: raise RuntimeError("assertions required")
    if "--" in sys.argv: blender(Path(sys.argv[-1]))
    else: run()

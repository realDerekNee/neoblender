"""Enforce the common lease for the Blender process, outputs and pass reconstruction."""
from sample import *
def run(label,tests,seeds,spp,script="cpu.py"):
    lease()
    state()
    blend=U/"perfume_glass.blend"
    assert sha(blend)=="d86ac79332ed7d5e20140cff4f6c65759f38652d07866ca91618e980af4a794c"
    inputs=[dict(id=f"{name}-{s}",seed=s,spp=spp,set=actions) for name,actions in tests.items() for s in seeds]
    tmp=U/label
    tmp.mkdir(exist_ok=True)
    dump(tmp/"input.json",inputs)
    env={k:v for k,v in os.environ.items() if not k.startswith(("NB_","HB_"))}
    with (tmp/"blender.log").open("w") as log:
        result=sp.run(["nice","-n","13","/Applications/Blender.app/Contents/MacOS/Blender","-b","--factory-startup",
             "-Y",blend,"--python-exit-code","2","-P",J/script,"--",tmp],cwd=tmp,stdout=log,stderr=sp.STDOUT,env=env)
    if result.returncode:raise RuntimeError((tmp/"blender.log").read_text()[-1200:])
    meta=read(tmp/"meta.json")
    assert meta["version"]=="5.3.0" and meta["device"]=="CPU" and set(meta["cases"])=={x["id"] for x in inputs}
    dump(D/(label+".json"),meta)
    files=[tmp/(x["id"]+".exr") for x in inputs]
    sp.run([U/"exr",*files],check=True,cwd=tmp)
    rows=[]
    for item,p in zip(inputs,files):
        imgs={n.name.split(".exr.")[1][:-4]:np.fromfile(n,"<f4").reshape(69,59,3)
                for n in tmp.glob(p.name+".*.f32")}
        short={"Diffuse":"Diff","Glossy":"Gloss","Transmission":"Trans","Direct":"Dir",
               "Indirect":"Ind","Color":"Col","Emission":"Emit","Environment":"Env","Combined":"Combined"}
        imgs={"".join(short[t] for t in name.split()):x for name,x in imgs.items()}
        assert "Combined" in imgs,imgs.keys()
        for k in ("Diff","Gloss","Trans"):
            for how in ("Dir","Ind"):
                imgs[k+how+"RGB"]=imgs[k+how]*imgs[k+"Col"]
        combo=sum(imgs[k+h+"RGB"] for k in ("Diff","Gloss","Trans") for h in ("Dir","Ind"))+imgs["Emit"]+imgs["Env"]
        delta=float(abs(combo-imgs["Combined"]).max())
        for k,x in imgs.items():
            assert np.isfinite(x).all()
            rows.append(dict(name=item["id"].split("-")[0],seed=item["seed"],spp=spp,layer=k,
                         residual=delta,**stats(x)))
        print(item["id"],imgs["Combined"].mean(),delta,flush=True)
    save(D/(label+".csv"),rows)
    state()
    lease()
if __name__=="__main__":
    label=sys.argv[1]
    if label=="base":run("cycles-base",{"stock":{}},[365,2027],1024)
    if label=="depth":
        tests={"stock":{}}
        for n in [0,1,2,3,4,5,6,8]: tests[f"t{n}"]=dict(transmission_bounces=n)
        for n in [0,1,2]:tests[f"g{n}"]=dict(glossy_bounces=n)
        tests.update(nocaustic=dict(caustics_reflective=False,caustics_refractive=False),
                 noreflect=dict(caustics_reflective=False),norefract=dict(caustics_refractive=False),
                 unclamped=dict(sample_clamp_indirect=0),noblur=dict(blur_glossy=0))
        run("cycles-depth",tests,[365,2027],1024)
    if label=="mask":
        tests={"stock":{}}
        for how in "dummy dummyexit always back tir outertir innertir exit outerexit innerexit subcritical".split():
            tests[how]={"mask":how}
        tests["stockend"]={}
        run("cycles-mask",tests,[365,2027],2048)
    if label in ("testlight","light"):
        tests={"stock":{}}
        keys="plain on off t4 t6 t8 g2" if label=="testlight" else "plain on off t0 t1 t2 t3 t4 t5 t6 t7 t8 t9p g0 g1 g2 g3p d0 d1p shot_strip_l shot_strip_r shot_back shot_top shot_key"
        for mode in keys.split():tests[mode]={"light":mode}
        tests["stockend"]={}
        if label=="testlight":run("cycles-testlight",tests,[365],128)
        else:run("cycles-light",tests,[365,2027],1024)

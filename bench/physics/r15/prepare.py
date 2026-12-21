"""Prepare a new scratch directory, or verify the existing inputs without rewriting them."""
from trial import J, U, E, R, INPUT, FREEZE, SHAS, SCENES, sha, sp, sys, budget
import runpy

def source(name):
    return sp.check_output(["git","show",FREEZE+":"+name],cwd=R)

def put(rel,content):
    out=U/rel
    if out.exists():
        assert out.is_file() and out.read_bytes()==content,rel
        return
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("xb") as f:
        f.write(content)

def prepare():
    E.mkdir(exist_ok=True)
    (U/"log").mkdir(parents=True,exist_ok=True)
    assert not (U/"device-stop").exists()
    for rel in ("studio/scenes.py","cycles_gpu_bench.py","integrated/product_controls.py","integrated/scene_profile.py"):
        put(rel.removeprefix("studio/"),source("bench/"+rel))
    assert source("bench/integrated/equal_noise.py")== (J/"equal_noise.py").read_bytes()
    put("inputs/opaque.nb",source("bench/core/dial.nb"))
    put("inputs/plane.nb",source("bench/core/precision.nb"))
    scenes=runpy.run_path(str(U/"scenes.py"))["SCENES"]
    for i,(name,shot) in enumerate((("perfume","glass_dark"),("phone","hero_dark"),("speaker","float_light"))):
        body,subject=scenes[name]()
        rel="inputs/"+SCENES[i]+".nb"
        put(rel,(body+'\nshot("'+shot+'", subject='+subject+')\n').encode())
        assert sha(U/rel)==SHAS[i]
    assert sha(INPUT/"perfume_glass.blend")=="d86ac79332ed7d5e20140cff4f6c65759f38652d07866ca91618e980af4a794c"
    assert sha(INPUT/"common.npy")=="d5cd45662fdf1823ca7aee638c0a468ce99ffb73bb474b3a6ac928b939a2c94e"
    print("Inputs checked",budget())

if __name__=="__main__":
    prepare()

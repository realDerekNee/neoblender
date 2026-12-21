from trial import *
from PIL import Image
lease()
p=U/"primary-00-cycles-0"
dest=U/"display"
dest.mkdir(exist_ok=True)
blend=INPUT/"perfume_glass.blend"
assert sha(INPUT/"common.npy")=="d5cd45662fdf1823ca7aee638c0a468ce99ffb73bb474b3a6ac928b939a2c94e"
launch("display",["/Applications/Blender.app/Contents/MacOS/Blender","-b","--factory-startup","-Y",blend,"--python-exit-code","2","-P",
                J/"reference.py","--",INPUT/"common.npy",next(p.glob("*.f32")),dest],dest,{})
read=lambda f:np.array(Image.open(f).convert("RGB"),dtype=int)
diff=abs(read(dest/"check.png")-read(p/"perfume_glass_cycles_512spp.png"))
row=dict(transform=get(dest/"transform.json"),source=sha(INPUT/"common.npy"),png=sha(dest/"truth.png"),
         max_err=int(diff.max()),mean_err=float(diff.mean()),changed=int((diff!=0).sum()))
print(row)
save(E/"display.json",row)
lease()

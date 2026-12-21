"""Only for untimed Cycles reference partitions. Refuse any timed production sweep."""
import os,json,sys,hashlib
from pathlib import Path
native=Path(__file__).resolve().with_name('native_tiles20.py')
assert __debug__ and hashlib.sha256(native.read_bytes()).hexdigest()==os.environ['R20_NATIVE_SHA']
ns={'__file__':str(native)}
text=native.read_text()
assert text.count('\nexec(compile(')==1
exec(compile(text.split('\nexec(compile(')[0],str(native),'exec'),ns)
config=json.loads(sys.argv[-1])
assert config['sweep'] in ('32:233:2','256:233:16,256:9941:16') and config['profile']=='scene'
source=ns['source']
needle="            record(c,'start')"
assert source.count(needle)==1
source=source.replace(needle,"""            assert spp==16*count and not c.use_denoising and not c.use_adaptive_sampling
            assert not settings['compositor'] and not take
            pos=len(times)
            if pos==0:
                acc=np.zeros((h,w,3),np.float64)
                checks=[]
            else:
                time.sleep(1.25)
            c.use_sample_subset=True
            c.sample_subset_length=16
            c.sample_offset=pos*16
            sc.update_tag()
            bpy.context.view_layer.update()
            assert c.use_sample_subset and (c.sample_offset,c.sample_subset_length)==(16*pos,16)
            t=time.perf_counter()
"""+needle)
lo=source.index('        stem = dest / (("" if take is None')
hi=source.index('        rows.append(',lo)
assert source[lo:hi].count('result.save_render')==2
extract=source[source.index('        result = bpy.data.images["Render Result"]',lo):hi]
extract=extract.replace('        result.save_render(str(stem.with_suffix(".png")), scene=sc)\n','')
extract=extract.replace('        scene_rgb.tofile(stem.with_suffix(".rgb"))\n','')
source=source[:lo]+'''            assert (c.sample_offset,c.sample_subset_length)==(16*pos,16) and c.use_sample_subset
            assert not c.use_adaptive_sampling and not c.use_denoising
            stem = dest / f"{spp}-{seed}-{pos}"
'''+''.join('    '+line for line in extract.splitlines(keepends=True))+'''            code=hashlib.sha256(scene_rgb).hexdigest()
            if code in checks:raise ValueError("duplicated sample interval")
            checks.append(code)
            acc+=scene_rgb
            print("R20_UNTIMED",json.dumps([spp,seed,pos*16,16,code,float(scene_rgb.mean()),elapsed]),flush=True)
            if elapsed>25000:raise ValueError("single untimed interval too long")
        assert len(checks)==count
        stem=dest/f"{spp}-{seed}"
        scene_rgb=np.asarray(acc/count,dtype="<f4")
        scene_rgb.tofile(stem.with_suffix(".rgb"))
        merged=bpy.data.images.new("Linear mean",width=w,height=h,alpha=True,float_buffer=True)
        merged.alpha_mode="PREMUL"
        pixels=np.ones((h,w,4),np.float32)
        pixels[:,:,:3]=scene_rgb[::-1]
        merged.pixels.foreach_set(pixels.ravel())
        merged.update()
        merged.save_render(str(stem.with_suffix(".png")), scene=sc)
        bpy.data.images.remove(merged)
        if len(rows)+1<len(job['sweep'].split(',')):time.sleep(1.25)
'''+source[hi:]
scope=dict(__name__='__main__',__file__=str(ns['script']),install_limit=ns['install_limit'],record=ns['record'])
exec(compile(source,str(ns['script']),'exec'),scope)

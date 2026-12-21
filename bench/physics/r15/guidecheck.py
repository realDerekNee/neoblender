"""Match the prefilter inputs and duplicate variants to isolate display jitter. Outside the timers."""
from trial import *
from PIL import Image
import struct
def run():
    lease()
    rows=[]
    for s in SEEDS[:2]:
        for idx,label in enumerate(("base","guard","guard","base")):
            with tempfile.TemporaryDirectory(dir=U) as td:
                d=Path(td)
                p=U/"inputs/phone_dark.nb"
                e=flags(s,.017)
                e["NB_DUMP_AOV"]=str(d/"before")
                tag=f"guides-{s}-{idx}-{label}"
                log,_=launch(tag,[binary(label,"gpu_bench"),"still",p,"1280","720","128","3",d],d,e)
                assert "trans false" in log and "oidn-quality-metal" in log
                buf=(d/"before.aov").read_bytes()
                assert struct.unpack_from('<II',buf)==(1280,720) and len(buf)==8+1280*720*36
                h=1280*720*12
                inputs=[hashlib.sha256(buf[8+k*h:8+(k+1)*h]).hexdigest() for k in range(3)]
                raw,=d.glob('*.f32')
                png,=d.glob('*.png')
                rows.append(dict(label=label,seed=s,inputs=inputs,linear=sha(raw),display=sha(png)))
                save(E/"guides.json",rows)
                print(tag,*[i[:9] for i in inputs],rows[-1]["linear"][:9],flush=True)
    lease()
if __name__=="__main__":run()

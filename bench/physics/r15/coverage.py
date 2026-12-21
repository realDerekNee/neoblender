"""GPU black-film sentinels. Only the number and projected size of interfaces vary."""
from trial import *

def pane(geometry):
    lines=['units("m")','env("dark_studio", strength=0)']
    for n,(y,width) in enumerate(geometry):
        lines.append(f'z{n} = box({width},0.05,6) | move(0,{y},0) | mat("clear_glass",color=#ffffff,ior=1.5,roughness=0,transmission=1,alpha=1)')
    lines.append('cam("c",pos=(0,-4,0),target=(0,0,0),lens=42)')
    return '\n'.join(lines)+'\n'

def main():
    lease()
    rows=[]
    for scenario,geo in (("one",[(0,8)]),("strip",[(0,8),(.5,1)]),("both",[(0,8),(.5,8)])):
        for label in ("base","guard"):
            with tempfile.TemporaryDirectory(dir=U) as td:
                d=Path(td)
                p=d/"u.nb"
                p.write_text(pane(geo))
                extra=flags(1061,.003)
                extra.update(DENOISE="0",NB_DENOISER="none")
                log,_=launch("coverage-"+label+"-"+scenario,[binary(label,"gpu_bench"),"still",p,"256","144","64","1",d],d,extra)
                remaining=re.findall(r"adaptive after\s+(\d+) spp:\s+([\d.]+)%",log)
                raw,=d.glob('*.f32')
                x=np.fromfile(raw,"<f4")
                assert "trans true" in log and len(x)==256*144*3
                row=dict(label=label,scenario=scenario,source=p.read_text(),active=remaining,mean=float(x.mean()),peak=float(x.max()))
                rows.append(row)
                print(label,scenario,remaining,x.max(),flush=True)
                save(E/"coverage.json",rows)
    lease()
if __name__=="__main__":main()

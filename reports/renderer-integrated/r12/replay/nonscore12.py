"""FIFO client only for unscored validation, GPU kernel diagnostics and non-timed inputs."""
from pathlib import Path
import os, sys, json, subprocess as sp
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'bench/integrated'))
import locked as api
from check_only12 import tests_only
def validation(args,**kw):
    return sp.run([sys.executable,Path(__file__).resolve(),'validate',*args],**kw)
def permitted(argv):
    if len(argv)<2:return False
    name=Path(argv[0]).resolve()
    area=Path(__file__).resolve().parent
    if name==area/'r1-r12/.audit/candidate':return argv[-1]=='metal'
    if name.is_relative_to(area/'motion12'):
        return name.name in ('video-denoise-motion','video-10x-motion') and Path(argv[1]).name=='integrated.json'
    if name==area/'hop12/target/release/examples/gpu_bench':
        return argv[1]=='still' and Path(argv[2]).name=='perfume_glass.nb' and argv[3:7]==['1280','720','16','5'] and os.environ.get('NB_PROFILE_PASSES')=='1'
    if name in (area/'hop12/target/release/examples/production',api.ROOT/'target/intbin12/production'):
        j=json.loads(argv[1])
        return j['spp']==2 and j['tag'] in ('hop_count','hop_cut') and j['name']=='monster'
    if name!=Path('/Applications/Blender.app/Contents/MacOS/Blender').resolve() or '-P' not in argv:return False
    task=argv[argv.index('-P')+1]
    if Path(task).resolve()==api.REPORT/'integrated/r12/readme-preflight/open_cycles.py':
        return argv[-3]=='--' and argv[-2] in ('barcelona-pavilion','lone-monk','racing-car','scanlands','spring','junk-shop') and argv[-1] in ('open','cost')
    if task=='bench/production/capture.py':return True
    if task=='bench/production/cycles.py':return json.loads(argv[-1]).get('ref') is True
    if task=='bench/production/verify_display.py':return Path(argv[-1]).name=='cycles_512r.json'
    if task=='bench/caustics/cycles.py':return argv[-3] in ('chunk0','chunk2048','chunk4096','chunk6144','combine')
    if Path(task).resolve()==area/'worker12.py':
        return json.loads(argv[-1]).get('integration_audit') is True
    return False
if __name__=='__main__':
    if sys.argv[1]=='capture':
        assert sys.argv[2]=='capture'
        api.locked=validation
        api.production()
    elif sys.argv[1]=='validate':
        if not permitted(sys.argv[2:]):raise ValueError('no timings allowed here')
        before=api.quiet.competing
        api.quiet.competing=lambda *a,**kw:tests_only(before(*a,**kw))
        print('UNSCORED VALIDATION OR DIAGNOSTIC ONLY',file=sys.stderr,flush=True)
        sys.exit(api.inside(sys.argv[2:],os.environ['INTEGRATED_LOCK_OWNER']))
    else:raise ValueError(sys.argv[1])

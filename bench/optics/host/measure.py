"""Reproducible fresh-process runs using CPU only. No shell or daemon."""
from pathlib import Path
import hashlib, json, os, subprocess, sys, time

def cpu_env(home, workers=4):
    env={k:v for k,v in os.environ.items() if not k.startswith(('NB_','HB_','NEOBLENDER_','RAYON_','BENCH_'))}
    env.update(NB_DISABLE_METAL='1',NB_DEVICE='cpu',NB_OIDN_DEVICE='cpu',NB_BENCH_STOP_ON_RESET='1',
               NB_CACHE_DIR=str(home/'cache'),NB_VIDEO_RGB='1',NB_ADAPTIVE='0',RAYON_NUM_THREADS=str(workers),
               NEOBLENDER_DAEMON='0',NEOBLENDER_LIVE='',TMPDIR=str(home))
    return env

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as fp:
        for chunk in iter(lambda: fp.read(1024*1024), b''):h.update(chunk)
    return h.hexdigest()

def invoke(args,env,work,cwd=None,success=True):
    assert not sys.flags.optimize
    log,err=work/'stdout.json',work/'stderr.log'
    with log.open('wb') as out,err.open('wb') as errors:
        t=time.monotonic()
        p=subprocess.Popen(args,env=env,stdout=out,stderr=errors,cwd=cwd)
        _,status,ru=os.wait4(p.pid,0)
        elapsed=1000*(time.monotonic()-t)
        p.returncode=os.waitstatus_to_exitcode(status)
    data=log.read_bytes()
    assert (p.returncode==0)==success,(args,p.returncode,data[-930:],err.read_bytes()[-720:])
    obj=json.loads(data)
    assert obj['ok']==success
    return obj,dict(wall_ms=elapsed,user_ms=1000*ru.ru_utime,sys_ms=1000*ru.ru_stime,
                    peak_mib=ru.ru_maxrss/(1024**2 if sys.platform=='darwin' else 1024))
def rgb(path):
    data=subprocess.check_output(['ffmpeg','-v','error','-nostdin','-threads','1','-hwaccel','none','-i',path,
                                 '-map','0:v:0','-pix_fmt','rgb24','-fps_mode','passthrough','-f','rawvideo','-'])
    return hashlib.sha256(data).hexdigest(),len(data)
def write(path,obj):
    path.write_text(json.dumps(obj,indent=1,ensure_ascii=False,allow_nan=False))

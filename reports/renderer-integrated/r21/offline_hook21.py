"""Bans launches from Python unit tests other than CPU-only lock and memory-map helpers."""
import os,sys
def protect(event,args):
    if event=='subprocess.Popen':
        proc=args[1]
        if isinstance(proc,(list,tuple)) and len(proc)>=3 and os.path.realpath(proc[0])==os.path.realpath(sys.executable) and proc[1]=='-c' and ('fcntl.lockf(' in proc[2] or 'mmap.mmap(' in proc[2] or proc[2].startswith(('import os; assert os.environ[','print(','pass','from pathlib import Path; import sys; p=Path(sys.argv[1]);','import time; time.sleep('))):return
        if list(proc)==['git','rev-parse','HEAD']:return
        raise RuntimeError('Blocked by offline test mode: '+os.path.basename(args[0]))
    if event=='socket.connect' and isinstance(args[1],tuple) and args[1][0] in ('127.0.0.1','::1'):return
    if event in ('os.system','os.exec','os.posix_spawn','socket.connect'):raise RuntimeError('Offline: '+event)
    if event=='open' and isinstance(args[0],str) and '/.scene-library/' in args[0]:
        raise RuntimeError('No asset use in offline tests')
sys.addaudithook(protect)
os.environ['R21_HOST_PROTECTED']='1'

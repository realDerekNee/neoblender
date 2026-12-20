"""Only record the attribution hints of newly visible, external render processes during our own lease."""
import threading,os,re,time,subprocess as sp,json
from locked import LOCK,REPORT,ROOT
def observe():
    owner=os.environ['INTEGRATED_LOCK_OWNER'];seen=set()
    log=REPORT/'integrated/r12/monitor'/('lease-'+owner+'.jsonl')
    while LOCK.read_text().strip()==owner:
        lines=sp.run(['ps','-ax','-o','pid=,ppid=,etime=,command='],text=True,capture_output=True).stdout.splitlines()
        jobs={l.split(None,3)[0]:l.split(None,3)[1:] for l in lines if len(l.split(None,3))==4}
        for pid,(ppid,age,cmd) in jobs.items():
            name=cmd.split()[0].split('/')[-1]
            if name not in ('Blender','ffmpeg','build-script-build','gpu_bench','production','neoblender','volume_frames','filter','direction') or pid in seen:continue
            a=pid;family=[];chain=set()
            while a in jobs and a not in chain and a not in ('0','1',owner):
                chain.add(a);par,_,line=jobs[a];family.append(line);a=par
            if a==owner:continue
            seen.add(pid)
            # Never log full commands, paths to sockets, environment variables or free text.
            matches=sorted(set(re.findall(r'/\.worktrees/([a-zA-Z0-9_\-]+)/',' '.join(family))))
            hints=sorted(set(re.findall(r'(?:/|\s)([\w-]+\.(?:py|sh|blend))(?:\s|$)',' '.join(family))))
            with log.open('a') as fp:
                print(json.dumps(dict(time=time.strftime('%F %T'),holder=owner,pid=pid,parent=ppid,age=age,exe=name,worktrees=matches,files=hints)),file=fp)
        time.sleep(.93)
threading.Thread(target=observe,daemon=True).start()

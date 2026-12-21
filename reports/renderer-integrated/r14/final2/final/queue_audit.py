"""Cross-check the R14 client log with the official GPU lease log. Read-only with respect to both logs."""
import csv, json, re
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
D=Path(__file__).resolve().parent
LOCAL=ZoneInfo('America/Los_Angeles')
DEST=ZoneInfo('Asia/Taipei')
def read(path):return json.loads(path.read_text())
def taipei(epoch):return datetime.fromtimestamp(epoch,DEST).isoformat()
def main():
    registry=read(D/'registry.json')
    events={}
    for line in (D/'queue.log').read_text().splitlines():
        raw,kind,scene,*args=line.split()
        q=events.setdefault(scene,{})
        assert kind not in q
        if kind=='TAKE':q['owner']=args[0]
        elif kind=='END':assert args[0]==q['owner']
        elif kind=='RETURN':q['rc']=int(args[0])
        q[kind]=int(raw)
    records=[];src=[]
    log=D.parents[4]/'.gpu-queue/log.txt'
    lines=log.read_text().splitlines()
    taken=0
    for key,t in events.items():
        if 'RETURN' not in t:continue
        assert registry['start']<=t['REQUEST']<=t['TAKE']<t['END']<=t['RETURN']<=registry['stop']+15
        assert t['REQUEST']>=taken
        taken=t['RETURN']
        pid=t['owner']
        got={}
        for x in lines:
            assert key in registry['suite']+registry['untuned'] or re.fullmatch(r'filmseq[1-4]|filmref',key)
            entry=('../../neoblender-renderer/integrated/r14/final2/final/dk_start15.sh'
                   if key in registry['untuned'] else '.integrate/rc15/delivery_start13.sh')
            if not x.endswith(' '+entry+' '+key):continue
            match=re.match(r'^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\s+(take|free)\s+nb-integrated-r4\s+pid\s+(\d+)\s',x)
            if not match or match.group(3)!=pid:continue
            time=int(datetime.strptime(match.group(1),'%Y-%m-%d %H:%M:%S').replace(tzinfo=LOCAL).timestamp())
            if not t['REQUEST']-1<=time<=t['RETURN']+1:continue
            assert match.group(2) not in got
            got[match.group(2)]=time;src.append(x)
        assert got.keys()=={'take','free'} and abs(got['take']-t['TAKE'])<=2 and 0<=got['free']-t['END']<=2,(key,got,t)
        assert max(got['free']-got['take'],t['END']-t['TAKE'])<570
        lease=D/f'lease-{key}.json'
        rec=read(lease) if lease.exists() else {}
        if rec:assert rec['head']==registry['head'] and rec['scene']==key and rec['owner']==pid
        clean=rec.get('exclusive') is True and t['rc']==0
        if t['rc']==0:assert clean
        records.append({'scene':key,'pid':pid,'request':taipei(t['REQUEST']),'take':taipei(t['TAKE']),'end':taipei(t['END']),
            'return':taipei(t['RETURN']),'wait_s':t['TAKE']-t['REQUEST'],'held_s':t['END']-t['TAKE'],
            'fifo_wall_s':got['free']-got['take'],'return_code':t['rc'],'clean_ticket':clean,
            'batch_log':f'batch-{key}.log','head':registry['head']})
    assert len(src)==2*len(records)
    (D/'fifo-receipts.log').write_text('\n'.join(src)+'\n')
    with (D/'tickets.csv').open('w') as fp:
        w=csv.DictWriter(fp,fieldnames=records[0],lineterminator='\n');w.writeheader();w.writerows(records)
    print('Tickets',len(records),'clean',sum(r['clean_ticket'] for r in records),'wait',sum(r['wait_s'] for r in records),'held',sum(r['held_s'] for r in records),'longest',max(r['held_s'] for r in records))
if __name__=='__main__':main()

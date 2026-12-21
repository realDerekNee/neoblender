"""Read the R17 FIFO transcript and refuse partial or dirty leases, including before the failed job."""
import csv,json,re,hashlib
from pathlib import Path
r=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def sha(p):
    with Path(p).open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()
def write(obj,p):
    p.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
def table(rows,p):
    assert rows
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
trees={z['name']:z['tree'] for z in csv.DictReader((r/'stages.csv').open())}
parents={z["stage"]:z["parent"] for z in csv.DictReader((r/'series.csv').open())}
def leases():
    log={}
    for line in (r/'queue.log').read_text().splitlines():
        t,k,name,*args=line.split()
        row=log.setdefault(name,{})
        assert k not in row
        row[k]=int(t)
        if k=='TAKE':row['owner']=args[0]
        if k=='END':assert row['owner']==args[0]
        if k=='RETURN':row['rc']=int(args[0])
    good={}
    prev=0
    for name,a in log.items():
        if 'RETURN' not in a:continue
        assert prev<=a['REQUEST']<=a.get('TAKE',a['RETURN'])<=a.get('END',a['RETURN'])<=a['RETURN']
        prev=a['RETURN']
        if a['rc']==0:
            assert a['END']-a['TAKE']<=570 and a['owner'] not in good
            good[a['owner']]=name
    return log,good
def job(path,owner,tree=None,program=None):
    m=read(path/'request.json')
    label=good[owner]
    assert m['owner']==owner and m['exclusive_preflight']
    if tree:assert m['head']==tree
    if program:assert m['program']==program
    log=(path/'run.log').read_text()
    assert not re.search(r'(?mi)^DISCARD|GPU Hang|kIOGPU|MTLCommandBufferError|CPU fallback|Metal retry',log)
    assert ' lock '+owner+' ' in log and ' end '+owner+' 0' in log
    return m
def qualified(n,c):
    return n['noise_pct']<=c['noise_pct'] and all(abs(x['bias_pct'])<=2 and x['worst_pct']<=3 for x in [n,c])
q,good=leases()
if __name__=='__main__':
    rows=[]
    for name,a in q.items():
        if 'RETURN' not in a:continue
        rows.append(dict(label=name,owner=a.get('owner'),request=a['REQUEST'],start=a.get('TAKE'),end=a.get('END'),
                         wait_s=a.get('TAKE',a['RETURN'])-a['REQUEST'],lease_s=a.get('END',0)-a.get('TAKE',0),exit=a['rc']))
    table(rows,r/'leases.csv')
    print('leases',len(rows),'clean',len(good),'longest',max(z['lease_s'] for z in rows))

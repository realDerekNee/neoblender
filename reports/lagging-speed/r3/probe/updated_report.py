from pathlib import Path
import statistics as st,sys,json,re,csv,hashlib,os
D=Path(os.environ.get('R3_DATA',Path(__file__).resolve().parent))
update = 'update' in sys.argv
base = 'changed' if update else 'counts'
prefix = 'updated-' if update else 'gpu-'
out=Path(os.environ.get('R3_OUT',D/'tables'))
def write(name,rows):
    with (out/name).open('w',newline='') as f:
        c=csv.DictWriter(f,lineterminator='\n',fieldnames=list(dict.fromkeys(k for row in rows for k in row)));c.writeheader();c.writerows(rows)
def main():
    rows=[]; meta=[]; norms=[]
    for code in ['h','c']:
        stages=['adaptive','dilate','queues','intersect','shade','shadow','resolve'] if code=='h' else ['fused']
        layouts=[]
        for i,p in enumerate(sorted((D/base/code).glob('*-meter*'))):
            log=(p/'log').read_text()
            r=json.loads((p/'stats.json').read_text())
            so=r['hot'] if code=='h' else r['raw']
            results=log.split('LAB end ')
            tags=[e for e in log.splitlines() if e.startswith(('LAB pso ','LAB constants ','LAB buffer ','LAB threadgroups ','LAB wf_tg ','LAB grid '))]
            side='ABBA'[i]
            assert len(results)==4
            texts=sorted(set(tags))
            layouts.append(texts)
            for line in texts:
                meta.append(dict(scene=code,process=p.name,side=side,kind=line.split()[1],item=line.split(' ',2)[2],occurrences=tags.count(line)))
            for j in range(3):
                part=results[j]
                counters={k:(int(t)*1e-6,int(n),int(bad)) for k,t,n,bad in re.findall(r'LAB counter timestamp (\w+) (\d+) (\d+) (\d+)',part)}
                assert set(counters)==set(stages) and not any(b for t,n,b in counters.values())
                total=int(results[j+1].splitlines()[0])
                assert total==sum(n for t,n,b in counters.values())
                assert total == (1492 if code=='h' else 4) or (update and code=='h' and side=='B' and 0<total<1492)
                def take(pat):
                    matches=re.findall(pat,log)
                    return float(matches[j]) if len(matches)==3 else ''
                extra={}
                if j:
                    k=j-1 if code=='h' else j
                    for key,source in [('wall_ms','ms'),('trace_ms','trace' if code=='h' else 'trace_ms'),('denoise_ms','denoise' if code=='h' else 'denoise_ms')]:
                        extra[key]=so[source][k]
                    extra['other_ms']=extra['wall_ms']-extra['denoise_ms']-extra['trace_ms']
                row=dict(scene=code,order=i,arm=side,ticket=r['ticket'],frame=j,encoders=total,
                    builds=sum(e.startswith('LAB pso ') for e in part.splitlines()),scene_cached=re.findall(r'cache_hit (true|false)',log)[j],
                    gpu_as_ms=take(r'gpu AS build\s+([0-9.]+) ms'),gpu_kernel_ms=take(r'gpu kernel\s+([0-9.]+) ms'),
                    upload_ms=take(r'hb: upload\s+([0-9.]+) ms'),readback_ms=take(r'hb: readback\s+([0-9.]+) ms'),
                    **extra,**{k+'_ms':round(t,6) for k,(t,n,bad) in counters.items()},**{k+'_n':n for k,(t,n,bad) in counters.items()})
                rows.append(row)
        assert len(layouts)==4
        for side in ('A','B'):
            samples=[r for r in rows if r['scene']==code and r['arm']==side and r['frame']]
            info={k:round(st.median(r[k] for r in samples),4) for k in samples[0] if k.endswith('_ms') and samples[0][k]!=''}
            print(code,side,info, 'builds',[x['builds'] for x in samples])
            norms.append(dict(scene=code,arm=side,**info))
        diff=set().union(*(set(z)^set(layouts[0]) for z in layouts))
        print('layout differences',len(diff),sorted(diff)[:4])
    write(prefix+'frames.csv',rows);write(prefix+'bindings.csv',meta);write(prefix+'medians.csv',norms)
if __name__=='__main__':main()

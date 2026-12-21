from receipts17 import *
evidence=[]
for device,label in [('cpu','lazyCpuQ'),('metal','lazyMetalQ')]:
    if device=='metal':assert q[label]['rc']==0
    for name in ['speedFc','lazy','lazyCpu']:
        meta=read(r/'builds'/('physical-'+name+'.json'))
        tree=read(r/'lazyCpu.json' if name=='lazyCpu' else r/'builds'/(name+'.json'))['tree']
        assert tree==meta['tree']
        for profile in ['product','physics']:
            key=name+'-'+profile
            path=r/label/key
            if device=='metal':job(path,q[label]['owner'],tree,meta['binary'])
            for group,n in [('common',45),('needle',6)]:
                src=r/label/(key+'-'+group+'.csv')
                rows=list(csv.DictReader(src.open()))
                assert len(rows)==len(set(row['check'] for row in rows))==n
                passed=sum(row['passed'].lower() in ('true','1') for row in rows)
                evidence.append(dict(stage=name,device=device,profile=profile,group=group,n=n,passed=passed,
                        errors=' / '.join(row['check'] for row in rows if row['passed'].lower() not in ('true','1')),
                        tree=tree,probe=meta['binary'],input_sha=sha(path/'inputs.json'),csv_sha=sha(src)))
table(evidence,r/'lazy-physics.csv')
print(len(evidence),'groups',sum(x['passed'] for x in evidence),'of',sum(x['n'] for x in evidence))

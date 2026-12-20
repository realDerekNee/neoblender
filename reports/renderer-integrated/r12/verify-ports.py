from pathlib import Path
import subprocess as sp,csv,hashlib
root=Path(__file__).resolve().parent
def git(*args):
    return sp.check_output(['git',*args],text=True).strip()
def verify(sha):
    sp.run(['git','merge-base','--is-ancestor',sha,'HEAD'],check=True)
    return git('rev-parse',sha)
with (root/'port-check.csv').open('w') as out:
    w=csv.writer(out,lineterminator='\n')
    w.writerow(['entry','sha','ancestor','subject'])
    checks='ff2dbc7 92781ca bb17d29 08c7a7e 6d1550b ec7f60d 39c5ffe 87176b1 5a0c259 beb634d7 34e58f45 8a1ba0f1 75e3c159 e6377f99 8cc86471 5d45ce4f 4eb4e171 64a7849d'.split()
    for rev in checks:
        w.writerow([rev,verify(rev),'yes',git('show','-s','--format=%s',rev)])
    for file in ['ports.txt','refs.txt']:
        for row in (root/file).read_text().splitlines():
            name,sha,*_=row.split()
            assert file!='ports.txt' or git('rev-parse','origin/'+name)==sha
            w.writerow([name,verify(sha),'yes',git('show','-s','--format=%s',sha)])
for order in ([('17fb857','beb634d7'),('40b7945','34e58f45'),('abeeccb','8a1ba0f1'),('93b7dcd','75e3c159'),('a1422d9','e6377f99')],):
    def pid(sha):
        raw=sp.check_output(['git','show',sha])
        return sp.check_output(['git','patch-id','--stable'],input=raw,text=False).decode().split()[0]
    text=[]
    for source,merged in order:
        text.append(f'{source} {merged} patch-id {pid(source)} {pid(merged)}')
    (root/'r6-patch-ids.txt').write_text('\n'.join(text)+'\n')

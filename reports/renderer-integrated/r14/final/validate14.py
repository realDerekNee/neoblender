"""Check R14 report consistency against the frozen release and its original FIFO receipts."""
import csv, hashlib, json, re, subprocess, sys
from pathlib import Path

D=Path(__file__).resolve().parent
Z=D.parent
sys.path.insert(0,'.integrate/rc14')
import delivery13 as a, frozen13

def read(p):
    return json.loads((D/p).read_text())
def rows(p):
    with (D/p).open() as f:
        return list(csv.DictReader(f))
def git(*args):
    return subprocess.check_output(['git',*args],text=True).strip()
def digest(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def md(path):
    lines=(D/path).read_text().splitlines()
    return [[x.strip().replace('**','') for x in line.strip('|').split('|')] for line in lines if line.startswith('|')][2:12]
def check():
    assert __debug__
    frozen13.release()
    a.verify()
    reg=read('registry.json')
    assert reg==a.registry()
    freeze=reg['head']
    assert freeze==git('log','-1','--format=%H','--grep=^FREEZE ')
    assert git('branch','--show-current')=='explore/renderer-integrated'
    ports=rows('../audit/ports-556902f7.csv')
    assert len(ports)==48 and sum(r['check'].startswith('audit/port-') for r in ports)==6
    for row in ports:
        git('merge-base','--is-ancestor',row['landed'],freeze)
    ids=[i['landed'] for i in ports if i['check'].startswith('R10 ')]
    assert len(ids)==5 and [r['origin'][:8] for r in ports if r['check'].startswith('R10 ')]==['c865bcca','9256147e','bbd24847','0e9fd7de','6fbbc60a']
    for p,q in zip(ids,ids[1:]):
        git('merge-base','--is-ancestor',p,q)
    evidence=read('verified.json')
    roster=rows('summary.csv')
    tickets=rows('tickets.csv')
    queue={r['scene']:r for r in tickets}
    assert [r['scene'] for r in tickets][:10]==reg['suite']
    assert all(r['head']==freeze and int(r['held_s'])<570 for r in tickets)
    assert {k for k in reg['suite'] if queue[k]['return_code']!='0'}=={'film','perfume_glass'}
    assert all(r['owner']==queue[r['scene']]['pid'] for r in roster[:10])
    assert [r['id'] for r in roster if r['certified']=='True'][:6]==['junkshop','spring','monster','classroom','phone','speaker']
    assert not read('errors.json') and read('internal.json') is None
    assert all(not r['ratio'] for r in roster if r['certified']=='False')
    assert not a.complete_suite() and a.film_progress()==8
    # Check all human-facing rows, including both failures, and block changes to the scene lists.
    internal=md('REPORT.md')
    assert len(internal)==10
    for key,m in zip(['phone_dark','perfume_glass','speaker_light','classroom','monster','volume','water','film','spring','junk'], internal,strict=True):
        assert m[-1]==queue[key]['pid']
        result=evidence.get(key)
        if result is not None:
            x=result['cycles_ms']/result['neo_ms']
            assert m[1:4]==[f"{result['cycles_ms']/1000:.3f}",f"{result['neo_ms']/1000:.3f}",f"{x:.3f}×"]
        else:
            assert m[1:4]==['—']*3
        if key in ('film','perfume_glass'):
            assert read('faults.json')['failed'][key]['receipt_status']==76
            continue
        rec=rows(key+'-trials.csv')
        cy,=[r for r in rec if r['tag']=='cycles']
        chosen=[r for r in rec if r['tag']!='cycles' and (not result or (r['tag']==result['tag'] and float(r['cap'])==result['cap']))]
        worst=lambda field:max(abs(float(r[field])) for r in chosen)
        assert m[4]==f"{float(cy['noise_pct']):.3f}% / {worst('noise_pct'):.3f}%",(m[4],key)
        assert m[5]==f"{worst('bias_pct'):.3f}% / {worst('worst_pct'):.3f}%",(m[5],key)
        assert all(r['energy_ok']=='True' and r['ref']==cy['ref'] for r in chosen)
        assert all((r['noise_ok']=='True')==bool(result) for r in chosen)
    hero=read('results.json')
    assert hero['status']=='incomplete' and not hero['holdout_win']
    for row,item,line in zip(rows('readme-scenes.csv'),hero['suite']['scenes'],md('README-DATA.md'),strict=True):
        assert line[0]==item['en'] and line[1]==item['detail_zh'] and (line[2]=='是')==item['untuned']
        assert line[-1]==row['source'].rsplit(':',1)[1] and item['id']==row['id']
        if item['x'] is not None:
            assert line[3:6]==[f"{item['cycles_s']:.4f}",f"{item['neo_s']:.4f}",f"{item['x']:.3f}×"],line
        else:
            assert line[3:5]==['—','—'] and '×' not in line[5]
    for row in rows('paired-png.csv'):
        for e in ('cycles','neo'):
            assert digest(row[e+'_png'])==row[e+'_sha256']
    for row in rows('product-png.csv'):
        assert digest(row['png'])==row['sha256']
    count=0
    for f in D.rglob('*.md'):
        for target in re.findall(r'\]\(([^)]*)\)',f.read_text()):
            assert (f.parent/target).is_file(),(f,target)
            count+=1
    missing=[r['id'] for r in hero['suite']['scenes'] if r['x'] is None]
    selected=[r['scene'] for r in roster[:10] if r['certified']=='True']
    assert len(selected)==6
    assert len(tickets)==14 and [t['scene'] for t in tickets[10:]]==reg['untuned']
    assert all(r['owner']==queue[r['scene']]['pid'] for r in roster[10:])
    assert all(t['request']>=tickets[9]['return'] for t in tickets[10:])
    blind_ok=[r['scene'] for r in roster[10:] if r['certified']=='True']
    assert len(missing)==5-len(blind_ok) and 'perfume' in missing
    assert all(item['result']!='封存' for item in hero['suite']['scenes'] if item['untuned'])
    assert [r['id'] for r in rows('readme-scenes.csv')]==[r['id'] for r in hero['suite']['scenes']]
    audit=read('holdout-audit.json')
    assert audit['original_ten_unchanged'] and audit['approved_by']=='DK'
    assert [r['scene'] for r in audit['scenes'] if r['certified']]==blind_ok
    assert len(rows('residuals.csv'))==22
    for file,n in [('collector-tests.log',14),('integration-tests.log',68)]:
        text=(D/file).read_text()
        assert f'Ran {n} tests' in text and '\nOK\n' in text
    result=dict(build=freeze,branch=git('branch','--show-current'),freeze_subject=git('show','-s','--format=%s',freeze),
                verified_ports_and_baseline=len(ports),checked_links=count,renderer_unchanged=True,
                internal_receipts=len(tickets[:10]),valid_tickets=sum(r['return_code']=='0' for r in tickets[:10]),
                total_wait_s=sum(int(r['wait_s']) for r in tickets[:10]),total_held_s=sum(int(r['held_s']) for r in tickets[:10]),
                max_held_s=max(int(r['held_s']) for r in tickets[:10]),certified=selected,readme_missing=missing,
                holdout_receipts=4,holdout_certified=blind_ok,holdout_all_won=hero['holdout_win'],
                holdout_held_s=sum(int(r['held_s']) for r in tickets[10:]),
                internal_aggregate=None,readme_status=hero['status'],scorer_errors=read('errors.json'),
                sha256={k:digest(D/k) for k in ['holdout-audit.json','holdout.csv','summary.csv','verified.json','certified.csv','tickets.csv','faults.json','internal.json','results.json','readme-scenes.csv','residuals.csv']})
    (D/'validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print('Release, 48 baseline checks, tickets, scores, README rows, paired image digests and',count,'report links checked.')
if __name__=='__main__':
    check()

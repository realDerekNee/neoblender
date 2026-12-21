"""Verify the original ten and the four DK-authorized holdout attempts without starting a GPU task."""
import csv,json,subprocess,sys,math,hashlib
from statistics import median
from pathlib import Path
from dk_holdout import a,l,D,BLIND,FREEZE,internal_finished_for_holdout
from project_mode14 import choose
from proof13 import verify_job
from seed14 import verify as seeds

BEFORE='7434bbb4befc4d94b004ade8d838a7c194fd395e'
def old(key):
    return subprocess.check_output(['git','show',BEFORE+':reports/renderer-integrated/r14/final/'+key])
def rows(name):
    with (D/name).open() as fp:return list(csv.DictReader(fp))

def internal():
    a.f.release();a.verify()
    assert internal_finished_for_holdout() and not a.complete_suite()
    for path in ('registry.json','faults.json','internal.json','residuals.csv'):
        assert (D/path).read_bytes()==old(path)
    for path,len_first in [('summary.csv',11),('tickets.csv',11),('queue.log',40),('fifo-receipts.log',20)]:
        historical=old(path).splitlines()
        assert len(historical)==(15 if path=='summary.csv' else len_first)
        assert (D/path).read_bytes().splitlines()[:len_first]==historical[:len_first]
    status=l.read(D/'verified.json')
    assert {s:status[s] for s in a.FIRST if s in status}==json.loads(old('verified.json'))
    before=json.loads(old('results.json'))
    now=l.read(D/'results.json')
    assert before['suite']['scenes'][:6]==now['suite']['scenes'][:6]
    assert before['final_build']==now['final_build'] and now['status']=='incomplete'
    assert not l.read(D/'errors.json') and l.read(D/'internal.json') is None

def cycle_info(d,lease,info):
    request,log=verify_job(d/'cycles',lease)
    cfg=json.loads(request['command'][-1])
    assert cfg['profile']=='scene' and cfg['sweep']=='32:17431:3' and cfg['scene']==d.name
    assert cfg['backend']=='cycles' and request['program']==l.digest(l.blender)
    result=l.read(d/'cycles/result.json')['result']
    raw,=[json.loads(line[7:]) for line in log.splitlines() if line.startswith('RESULT ')]
    assert result==raw and raw['version']=='02f0899d78e3'
    ctrl=raw['transport']
    assert ctrl['backend']=='GPU' and ctrl['rt']=='ON' and ctrl['devices']==['Apple M4 Pro (GPU - 20 cores)']
    assert not ctrl['use_adaptive_sampling'] and not ctrl['use_denoising']
    assert all(ctrl[k]==info[k] for k in ['camera','frame','compositor'])
    seeds([json.loads(line.split(' ',1)[1]) for line in log.splitlines() if line.startswith('INTEGRATED_SEED_END ')],cfg,ctrl)
    row,=raw['rows']
    assert row['seed']==17431 and row['spp']==32 and len(row['ms'])==3 and min(row['ms'])>0
    assert row['rgb_sha256']==l.digest(d/'cycles/32-17431.rgb')
    return dict(cycles_observed_s=median(row['ms'][1:])/1000,cycles_spp=32,resolution='x'.join(map(str,ctrl['res'])),
                cycles_seed=row['seed'],cycles_rgb=row['rgb_sha256'])

def item(ticket,row):
    key=row['scene']
    d=D/'huge'/key
    lease=l.read(D/f'lease-{key}.json')
    assert key in BLIND and lease['scene']==ticket['scene']==key
    assert lease['head']==row['head']==FREEZE and lease['owner']==ticket['pid']==row['owner']
    assert lease['exclusive'] and lease['limit']==530 and int(ticket['held_s'])<570
    assert row['untuned']=='True' and row['result']!='封存'
    inp=l.read(d/'input.json')
    entry=inp['source']
    req,msg=verify_job(d/'route',lease)
    info,=[json.loads(line[15:]) for line in msg.splitlines() if line.startswith('PROJECT_INPUTS ')]
    path=(l.report.parent/'.scene-library/dl'/entry['source']).resolve()
    assert str(path) in req['command'] and l.digest(path)==entry['sha256']
    assert inp['head']==FREEZE and req['program']==l.digest(l.blender)
    complete=ticket['return_code']=='0'
    good=row['certified']=='True'
    assert complete==a.exclusive(key)
    if not good:
        assert all(not row[field] for field in ('cycles_ms','neo_ms','ratio'))
    bill=dict(scene=key,build=FREEZE,pid=ticket['pid'],status=int(ticket['return_code']),untuned=True,
              source_sha256=entry['sha256'],camera=info['camera'],frame=info['frame'],compositor=info['compositor'],
              world_input=info['world_input'],light_inputs=','.join(info['light_inputs']),backend=None,
              cycles_observed_s=None,cycles_spp=None,cycles_seed=None,cycles_rgb=None,resolution=None,
              neo_spp=None,neo_observed_s=None,cycles_noise_pct=None,neo_noise_pct=None,
              cycles_bias_pct=None,cycles_worst_pct=None,neo_bias_pct=None,neo_worst_pct=None,
              certified=good,x=None,reason=None,evidence=None)
    assert not list(d.glob('timed-*.json')) and not list(d.glob('quality-*.json'))
    try:
        mode=choose(info)
    except ValueError as error:
        assert not complete and not good and not (d/'cycles').exists()
        assert str(error) in (D/f'batch-{key}.log').read_text()
        bill.update(reason=str(error),evidence=f'batch-{key}.log')
        return bill
    assert mode==l.read(d/'route.json')['backend']
    bill['backend']=mode
    if (d/'cycles/result.json').exists():
        bill.update(cycle_info(d,lease,info))
    if not complete:
        failure=(D/f'batch-{key}.log').read_text()
        log=d/'capture/run.log'
        if log.exists() and 'EXCLUDED capture' in failure:
            contents=log.read_text()
            lines=list(dict.fromkeys(line for line in contents.splitlines() if line.startswith('node_graph.Unsupported:')))
            assert lines and 'RuntimeError: incomplete export' in contents
            assert ' end '+lease['owner']+' 1' in contents and not (d/'trace').exists()
            bill.update(reason=' | '.join(lines),evidence=str(log.relative_to(D)))
        else:
            bill.update(reason=next((line for line in failure.splitlines() if 'EXCLUDED' in line),failure.strip().splitlines()[-1])[:220],
                        evidence=f'batch-{key}.log')
        assert not good
        return bill
    assert (d/'quality.json').is_file()
    pair=l.read(d/'timed.json')
    assert pair['cap']=={'instanced':12,'production':32}[mode] and pair['seed']==17431
    assert len(pair['ms'])==3 and min(pair['ms'])>0
    trials=rows(key+'-trials.csv')
    assert len(trials)==2
    cy,=[r for r in trials if r['tag']=='cycles']
    neo,=[r for r in trials if r['tag']==mode]
    assert neo['ref']==cy['ref'] and neo['seed']==cy['seed']=='17431'
    assert all(q['owner']==lease['owner'] and q['head']==FREEZE for q in trials)
    assert math.isclose(float(cy['ms'])/1000,bill['cycles_observed_s'])
    assert math.isclose(float(neo['ms']),median(pair['ms'][1:]))
    passed=all(abs(float(v['bias_pct']))<=2 and float(v['worst_pct'])<=3 for v in trials)
    noise_ok=float(neo['noise_pct'])<=float(cy['noise_pct'])
    assert good==(passed and noise_ok and row['physical']=='True')
    bill.update(neo_spp=pair['cap'],neo_observed_s=median(pair['ms'][1:])/1000,
                reason='通过' if good else '、'.join(x for x,test in [('噪声超限',noise_ok),('能量偏差超限',passed)] if not test),
                evidence=key+'-trials.csv')
    for key2,z in [('cycles',cy),('neo',neo)]:
        for field in ['noise_pct','bias_pct','worst_pct']:
            bill[key2+'_'+field]=float(z[field])
    if good:
        bill['x']=float(row['ratio'])
        assert math.isclose(bill['x'],bill['cycles_observed_s']/bill['neo_observed_s'])
    return bill

def main():
    internal()
    all_tickets=rows('tickets.csv')
    assert [t['scene'] for t in all_tickets]==list(a.FIRST+BLIND)
    tickets=all_tickets[10:]
    assert tickets[0]['request']>=all_tickets[9]['return']
    data=[item(q,r) for q,r in zip(tickets,rows('summary.csv')[10:],strict=True)]
    audit=dict(approved_by='DK',baseline_report=BEFORE,freeze=FREEZE,original_ten_unchanged=True,
               rule='Ten returned internal outcomes, including two documented GPU faults, precede the four fixed holdout attempts.',
               queue_prefix_sha256=hashlib.sha256(old('queue.log')).hexdigest(),
               closed_frozen_gate=not a.complete_suite(),fifo_wait_s=sum(int(q['wait_s']) for q in tickets),
               fifo_held_s=sum(int(q['held_s']) for q in tickets),longest_s=max(int(q['held_s']) for q in tickets),
               start=tickets[0]['take'],finish=tickets[-1]['return'],scenes=data)
    with (D/'holdout.csv').open('w') as file:
        writer=csv.DictWriter(file,fieldnames=list(data[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(data)
    l.write(audit,D/'holdout-audit.json')
    for r in data:
        print(r['scene'],r['backend'],r['cycles_observed_s'],r['neo_observed_s'],r['reason'],r['x'])
if __name__=='__main__':
    main()
